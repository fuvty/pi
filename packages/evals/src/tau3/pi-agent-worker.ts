import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import {
	type AssistantMessage,
	contentText,
	InMemoryCredentialStore,
	type TSchema,
	Type,
	type Usage,
} from "@earendil-works/pi-ai";
import {
	type AgentSession,
	createAgentSessionFromServices,
	createAgentSessionServices,
	ModelRuntime,
	type ProviderRequestTransform,
	SessionManager,
	SettingsManager,
	type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { configureHttpDispatcher } from "../../../coding-agent/src/core/http-dispatcher.ts";
import {
	adaptMiniSglRequestPayload,
	applyMiniSglContextResult,
	type MiniSglContextResult,
	readMiniSglContextRequestPayload,
} from "./minisgl-provider.ts";

type JsonObject = Record<string, unknown>;

type ToolSpec = {
	name: string;
	description: string;
	parameters: JsonObject;
};

type InitCommand = {
	type: "init";
	request_id: string;
	base_url: string;
	model: string;
	system_prompt: string;
	first_assistant_message: string;
	tools: ToolSpec[];
	max_tokens: number;
	thinking_level: "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
	sampling_params: JsonObject;
	headers: Record<string, string>;
	request_timeout_ms: number;
	tool_timeout_ms: number;
	context_bridge_enabled: boolean;
	session_dir?: string;
};

type TurnCommand = { type: "prompt"; request_id: string; content: string } | { type: "continue"; request_id: string };

type ToolResultReply = {
	type: "tool_result";
	request_id: string;
	content: string;
	error: boolean;
};

type PendingReply<T> = {
	resolve: (result: T) => void;
	reject: (error: Error) => void;
	timer: NodeJS.Timeout;
};

const PROVIDER = "minisgl-local";
const MAX_PROTOCOL_LINE_LENGTH = 16 * 1024 * 1024;
const ZERO_USAGE: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

let session: AgentSession | undefined;
let sessionManager: SessionManager | undefined;
let runtimeRoot: string | undefined;
let activeCommandId: string | undefined;
let toolTimeoutMs = 300_000;
let contextTimeoutMs = 600_000;
let contextBridgeEnabled = false;
let contextCallIndex = 0;
let contextCompletedForActiveTurn = false;
let initialized = false;
let closed = false;
const pendingToolResults = new Map<string, PendingReply<ToolResultReply>>();
const pendingContextResults = new Map<string, PendingReply<MiniSglContextResult>>();

function isObject(value: unknown): value is JsonObject {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(value: unknown, name: string): string {
	if (typeof value !== "string" || value.length === 0) throw new Error(`${name} must be a non-empty string`);
	return value;
}

function requirePositiveInteger(value: unknown, name: string): number {
	if (!Number.isSafeInteger(value) || (value as number) <= 0) {
		throw new Error(`${name} must be a positive integer`);
	}
	return value as number;
}

function requireBoolean(value: unknown, name: string): boolean {
	if (typeof value !== "boolean") throw new Error(`${name} must be a boolean`);
	return value;
}

function parseHeaders(value: unknown): Record<string, string> {
	if (value === undefined) return {};
	if (!isObject(value)) throw new Error("headers must be an object");
	const headers: Record<string, string> = {};
	for (const [name, headerValue] of Object.entries(value)) {
		headers[name] = requireString(headerValue, `headers.${name}`);
	}
	return headers;
}

function parseTools(value: unknown): ToolSpec[] {
	if (!Array.isArray(value)) throw new Error("tools must be an array");
	const names = new Set<string>();
	return value.map((rawTool, index) => {
		if (!isObject(rawTool) || rawTool.type !== "function" || !isObject(rawTool.function)) {
			throw new Error(`tools[${index}] must be an OpenAI function tool`);
		}
		const name = requireString(rawTool.function.name, `tools[${index}].function.name`);
		if (names.has(name)) throw new Error(`duplicate tool name: ${name}`);
		names.add(name);
		const description =
			typeof rawTool.function.description === "string" ? rawTool.function.description : `Tau3 tool ${name}`;
		const parameters = rawTool.function.parameters;
		if (!isObject(parameters)) throw new Error(`tools[${index}].function.parameters must be an object`);
		return { name, description, parameters };
	});
}

function parseInitCommand(value: JsonObject): InitCommand {
	const thinkingLevel = value.thinking_level;
	if (
		!(["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const).some(
			(candidate) => candidate === thinkingLevel,
		)
	) {
		throw new Error("thinking_level must be off, minimal, low, medium, high, xhigh, or max");
	}
	const resolvedThinkingLevel = thinkingLevel as InitCommand["thinking_level"];
	if (!isObject(value.sampling_params)) throw new Error("sampling_params must be an object");
	return {
		type: "init",
		request_id: requireString(value.request_id, "request_id"),
		base_url: requireString(value.base_url, "base_url"),
		model: requireString(value.model, "model"),
		system_prompt: requireString(value.system_prompt, "system_prompt"),
		first_assistant_message: requireString(value.first_assistant_message, "first_assistant_message"),
		tools: parseTools(value.tools),
		max_tokens: requirePositiveInteger(value.max_tokens, "max_tokens"),
		thinking_level: resolvedThinkingLevel,
		sampling_params: value.sampling_params,
		headers: parseHeaders(value.headers),
		request_timeout_ms: requirePositiveInteger(value.request_timeout_ms, "request_timeout_ms"),
		tool_timeout_ms: requirePositiveInteger(value.tool_timeout_ms, "tool_timeout_ms"),
		context_bridge_enabled: requireBoolean(value.context_bridge_enabled, "context_bridge_enabled"),
		...(value.session_dir === undefined ? {} : { session_dir: requireString(value.session_dir, "session_dir") }),
	};
}

function parseTurnCommand(value: JsonObject): TurnCommand {
	if (value.type !== "prompt" && value.type !== "continue") throw new Error("invalid turn command");
	const requestId = requireString(value.request_id, "request_id");
	if (value.type === "prompt") {
		return { type: "prompt", request_id: requestId, content: requireString(value.content, "content") };
	}
	if (value.type === "continue" && value.content !== undefined) {
		throw new Error("continue command must not include content");
	}
	return { type: "continue", request_id: requestId };
}

function writeProtocol(message: JsonObject): void {
	process.stdout.write(`${JSON.stringify(message)}\n`);
}

function writeError(requestId: string | undefined, error: unknown): void {
	const message = error instanceof Error ? error.message : String(error);
	writeProtocol({ type: "error", request_id: requestId ?? null, message });
}

function normalizeSegment(messages: AgentSession["messages"]): {
	events: JsonObject[];
	assistant: AssistantMessage;
} {
	const events: JsonObject[] = [];
	const assistantMessages: AssistantMessage[] = [];
	let toolResults = 0;
	let toolCalls = 0;
	let finalText: string | null = null;

	for (const message of messages) {
		if (message.role === "assistant") {
			assistantMessages.push(message);
			const text = contentText(message.content, "");
			const reasoningContent = message.content
				.filter((part) => part.type === "thinking")
				.map((part) => part.thinking)
				.filter(Boolean)
				.join("\n\n");
			const calls = message.content
				.filter((part) => part.type === "toolCall")
				.map((part) => ({
					id: part.id,
					type: "function",
					function: { name: part.name, arguments: JSON.stringify(part.arguments) },
				}));
			toolCalls += calls.length;
			const event: JsonObject = {
				role: "assistant",
				content: text || null,
				_stop_reason: message.stopReason,
			};
			if (reasoningContent) event.reasoning_content = reasoningContent;
			if (calls.length > 0) event.tool_calls = calls;
			events.push(event);
			if (text) finalText = text;
		} else if (message.role === "toolResult") {
			toolResults += 1;
			events.push({
				role: "tool",
				tool_call_id: message.toolCallId,
				content: contentText(message.content),
				_requestor: "assistant",
				...(message.isError ? { _error: true } : {}),
			});
		}
	}

	if (assistantMessages.length !== 1) {
		throw new Error(`Pi Tau turn must make exactly one model call; got ${assistantMessages.length}`);
	}
	const assistant = assistantMessages[0];
	if (["error", "aborted", "length", "pending", "deferred"].includes(assistant.stopReason)) {
		throw new Error(
			assistant.errorMessage ?? `Pi Tau turn ended with unsupported stop reason: ${assistant.stopReason}`,
		);
	}
	if (toolCalls !== toolResults) {
		throw new Error(`Pi Tau tool batch mismatch: calls=${toolCalls}, results=${toolResults}`);
	}
	if (toolResults === 0 && !finalText) {
		throw new Error("Pi Tau turn produced neither a tool batch nor final text");
	}

	return { events, assistant };
}

async function requestTool(name: string, toolCallId: string, argumentsValue: unknown): Promise<ToolResultReply> {
	if (!activeCommandId) throw new Error("tool execution has no active turn command");
	if (!isObject(argumentsValue)) throw new Error(`tool ${name} arguments must be an object`);
	const requestId = randomUUID();
	writeProtocol({
		type: "tool_call",
		request_id: requestId,
		turn_request_id: activeCommandId,
		tool_call_id: toolCallId,
		name,
		arguments: argumentsValue,
	});

	return await new Promise<ToolResultReply>((resolveResult, rejectResult) => {
		const timer = setTimeout(() => {
			pendingToolResults.delete(requestId);
			rejectResult(new Error(`timed out waiting for Tau3 tool result: ${name}`));
		}, toolTimeoutMs);
		pendingToolResults.set(requestId, { resolve: resolveResult, reject: rejectResult, timer });
	});
}

async function requestContext(payload: unknown): Promise<MiniSglContextResult> {
	if (!activeCommandId) throw new Error("context bridge has no active turn command");
	const request = readMiniSglContextRequestPayload(payload);
	const requestId = randomUUID();
	writeProtocol({
		type: "context_request",
		request_id: requestId,
		turn_request_id: activeCommandId,
		call_index: contextCallIndex,
		...request,
	});
	return await new Promise<MiniSglContextResult>((resolveResult, rejectResult) => {
		const timer = setTimeout(() => {
			pendingContextResults.delete(requestId);
			rejectResult(new Error("timed out waiting for Contextualize decision"));
		}, contextTimeoutMs);
		pendingContextResults.set(requestId, { resolve: resolveResult, reject: rejectResult, timer });
	});
}

async function initialize(command: InitCommand): Promise<void> {
	if (initialized) throw new Error("worker is already initialized");
	// This source worker bypasses Pi's CLI startup, so configure Undici here as
	// well. Otherwise its 300s body-idle default can terminate a valid long SSE
	// response before the explicitly configured provider timeout.
	configureHttpDispatcher(command.request_timeout_ms);
	runtimeRoot = await mkdtemp(join(tmpdir(), "pi-tau3-worker-"));
	toolTimeoutMs = command.tool_timeout_ms;
	contextTimeoutMs = command.request_timeout_ms;
	contextBridgeEnabled = command.context_bridge_enabled;

	const modelRuntime = await ModelRuntime.create({
		credentials: new InMemoryCredentialStore(),
		modelsPath: null,
	});
	let baseUrl = command.base_url.replace(/\/+$/, "");
	if (baseUrl.endsWith("/chat/completions")) baseUrl = baseUrl.slice(0, -"/chat/completions".length);
	else if (!baseUrl.endsWith("/v1")) baseUrl = `${baseUrl}/v1`;
	modelRuntime.registerProvider(PROVIDER, {
		name: "Local mini-sglang",
		baseUrl,
		apiKey: "local",
		authHeader: true,
		api: "openai-completions",
		headers: command.headers,
		models: [
			{
				id: command.model,
				name: `${command.model} (mini-sglang)`,
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 131_072,
				maxTokens: command.max_tokens,
				samplingParams: command.sampling_params,
				compat: {
					supportsStore: false,
					supportsDeveloperRole: false,
					supportsReasoningEffort: true,
					supportsUsageInStreaming: false,
					maxTokensField: "max_tokens",
					supportsStrictMode: false,
				},
			},
		],
	});
	const model = modelRuntime.getModel(PROVIDER, command.model);
	if (!model) throw new Error(`registered model is unavailable: ${PROVIDER}/${command.model}`);

	const cwd = join(runtimeRoot, "workspace");
	const agentDir = join(runtimeRoot, "agent");
	if (command.session_dir) await mkdir(resolve(command.session_dir), { recursive: true });
	sessionManager = command.session_dir
		? SessionManager.create(cwd, resolve(command.session_dir))
		: SessionManager.inMemory(cwd);
	const tools: ToolDefinition[] = command.tools.map((spec) => ({
		name: spec.name,
		label: spec.name,
		description: spec.description,
		parameters: Type.Unsafe<Record<string, unknown>>(spec.parameters as TSchema),
		executionMode: "sequential",
		execute: async (toolCallId, params) => {
			const result = await requestTool(spec.name, toolCallId, params);
			return {
				content: [{ type: "text", text: result.content }],
				details: { tauError: result.error },
			};
		},
	}));
	const transformProviderRequest: ProviderRequestTransform = async ({ payload }) => {
		const adapted = adaptMiniSglRequestPayload(payload, command.system_prompt);
		if (!contextBridgeEnabled) return adapted;
		const decision = await requestContext(adapted);
		const result = applyMiniSglContextResult(adapted, decision);
		contextCompletedForActiveTurn = true;
		return result;
	};
	const services = await createAgentSessionServices({
		cwd,
		agentDir,
		modelRuntime,
		settingsManager: SettingsManager.inMemory({
			compaction: { enabled: false },
			httpIdleTimeoutMs: command.request_timeout_ms,
			retry: {
				enabled: false,
				provider: { timeoutMs: command.request_timeout_ms, maxRetries: 0 },
			},
		}),
		resourceLoaderOptions: {
			systemPromptOverride: () => command.system_prompt,
			extensionFactories: [
				(pi) => {
					pi.on("tool_result", (event) => {
						if (isObject(event.details) && event.details.tauError === true) return { isError: true };
					});
				},
			],
		},
	});
	session = (
		await createAgentSessionFromServices({
			services,
			sessionManager,
			model,
			thinkingLevel: command.thinking_level,
			noTools: "builtin",
			customTools: tools,
			transformProviderRequest,
		})
	).session;
	session.setActiveToolsByName(tools.map((tool) => tool.name));
	session.setAutoCompactionEnabled(false);
	// This covers successful proxy tools and Pi-generated errors for unknown,
	// invalid, or truncated tool calls. Python applies the official Tau
	// step/error boundary before continuing this same AgentSession.
	session.agent.shouldStopAfterTurn = (turn) => turn.toolResults.length > 0;

	const greeting: AssistantMessage = {
		role: "assistant",
		content: [{ type: "text", text: command.first_assistant_message }],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: { ...ZERO_USAGE, cost: { ...ZERO_USAGE.cost } },
		stopReason: "stop",
		timestamp: Date.now(),
	};
	sessionManager.appendMessage(greeting);
	session.state.messages = sessionManager.buildSessionContext().messages;
	initialized = true;

	writeProtocol({
		type: "ready",
		request_id: command.request_id,
		session_id: session.sessionId,
		session_file: sessionManager.getSessionFile() ?? null,
		active_tools: session.getActiveToolNames(),
		compaction_enabled: session.autoCompactionEnabled,
		context_bridge_enabled: contextBridgeEnabled,
	});
}

async function runTurn(command: TurnCommand): Promise<void> {
	if (!initialized || !session) throw new Error("worker must be initialized before a turn");
	if (activeCommandId) throw new Error("another turn is already active");
	const before = session.messages.length;
	const startedAt = performance.now();
	contextCompletedForActiveTurn = false;
	activeCommandId = command.request_id;
	let turnError: unknown;
	try {
		if (command.type === "prompt") {
			await session.prompt(command.content, { expandPromptTemplates: false });
		} else {
			await session.agent.continue();
		}
	} catch (error) {
		turnError = error;
	} finally {
		activeCommandId = undefined;
	}
	if (turnError !== undefined) throw turnError;
	const segment = normalizeSegment(session.messages.slice(before));
	if (contextBridgeEnabled && !contextCompletedForActiveTurn) {
		throw new Error("Contextualize bridge was enabled but no decision completed");
	}

	const assistant = segment.assistant;
	writeProtocol({
		type: "turn_result",
		request_id: command.request_id,
		events: segment.events,
		usage: assistant.usage,
		latency_seconds: (performance.now() - startedAt) / 1000,
	});
	if (contextBridgeEnabled) contextCallIndex += 1;
}

function resolveToolResult(value: JsonObject): void {
	const requestId = requireString(value.request_id, "request_id");
	const pending = pendingToolResults.get(requestId);
	if (!pending) throw new Error(`unexpected tool_result request_id: ${requestId}`);
	if (typeof value.content !== "string") throw new Error("tool_result.content must be a string");
	if (typeof value.error !== "boolean") throw new Error("tool_result.error must be a boolean");
	clearTimeout(pending.timer);
	pendingToolResults.delete(requestId);
	pending.resolve({ type: "tool_result", request_id: requestId, content: value.content, error: value.error });
}

function resolveContextResult(value: JsonObject): void {
	const requestId = requireString(value.request_id, "request_id");
	const pending = pendingContextResults.get(requestId);
	if (!pending) throw new Error(`unexpected context response request_id: ${requestId}`);
	clearTimeout(pending.timer);
	pendingContextResults.delete(requestId);
	if (value.type === "context_error") {
		try {
			pending.reject(new Error(requireString(value.message, "message")));
		} catch (error) {
			pending.reject(error instanceof Error ? error : new Error(String(error)));
		}
		return;
	}
	if (value.type !== "context_result") {
		pending.reject(new Error(`unexpected context response type: ${String(value.type)}`));
		return;
	}
	pending.resolve({
		messages: value.messages as MiniSglContextResult["messages"],
		drop_message: value.drop_message as MiniSglContextResult["drop_message"],
	});
}

async function cleanup(): Promise<void> {
	if (closed) return;
	closed = true;
	for (const pending of pendingToolResults.values()) {
		clearTimeout(pending.timer);
		pending.reject(new Error("Pi Tau worker closed while waiting for a tool result"));
	}
	pendingToolResults.clear();
	for (const pending of pendingContextResults.values()) {
		clearTimeout(pending.timer);
		pending.reject(new Error("Pi Tau worker closed while waiting for a context decision"));
	}
	pendingContextResults.clear();
	session?.dispose();
	session = undefined;
	if (runtimeRoot) await rm(runtimeRoot, { recursive: true, force: true });
	runtimeRoot = undefined;
}

async function handleCommand(value: JsonObject): Promise<void> {
	const type = value.type;
	const requestId = typeof value.request_id === "string" ? value.request_id : undefined;
	try {
		if (type === "init") {
			await initialize(parseInitCommand(value));
		} else if (type === "prompt" || type === "continue") {
			await runTurn(parseTurnCommand(value));
		} else if (type === "close") {
			if (!initialized || !session) throw new Error("worker is not initialized");
			writeProtocol({
				type: "closed",
				request_id: requireString(value.request_id, "request_id"),
				session_id: session.sessionId,
				session_file: sessionManager?.getSessionFile() ?? null,
				stats: session.getSessionStats(),
			});
			await cleanup();
			input.close();
		} else {
			throw new Error(`unknown protocol command: ${String(type)}`);
		}
	} catch (error) {
		writeError(requestId, error);
	}
}

const input = createInterface({ input: process.stdin, crlfDelay: Number.POSITIVE_INFINITY });
let commandQueue = Promise.resolve();

input.on("line", (line) => {
	if (line.length > MAX_PROTOCOL_LINE_LENGTH) {
		writeError(undefined, new Error("protocol line exceeds maximum length"));
		return;
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(line);
		if (!isObject(parsed)) throw new Error("protocol message must be a JSON object");
		if (parsed.type === "tool_result") {
			resolveToolResult(parsed);
			return;
		}
		if (parsed.type === "context_result" || parsed.type === "context_error") {
			resolveContextResult(parsed);
			return;
		}
		if (parsed.type === "abort") {
			const requestId = requireString(parsed.request_id, "request_id");
			void session
				?.abort()
				.then(() => writeProtocol({ type: "aborted", request_id: requestId }))
				.catch((error: unknown) => writeError(requestId, error));
			return;
		}
	} catch (error) {
		writeError(isObject(parsed) && typeof parsed.request_id === "string" ? parsed.request_id : undefined, error);
		return;
	}
	commandQueue = commandQueue.then(() => handleCommand(parsed));
});

input.on("close", () => {
	void commandQueue.finally(cleanup);
});

process.on("SIGTERM", () => {
	void cleanup().finally(() => process.exit(143));
});

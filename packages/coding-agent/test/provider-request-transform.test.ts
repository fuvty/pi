import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type Api, type AssistantMessage, createAssistantMessageEventStream, type Model } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AuthStorage } from "../src/core/auth-storage.ts";
import {
	createAgentSessionFromServices,
	createAgentSessionServices,
	type ProviderRequestTransform,
} from "../src/core/sdk.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { createModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";

function createModel(): Model<Api> {
	return {
		id: "context-delivery-model",
		name: "Context Delivery Model",
		api: "openai-completions",
		provider: "context-delivery-provider",
		baseUrl: "https://provider.invalid/v1",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 4096,
	};
}

function createAssistantMessage(model: Model<Api>): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text: "ok" }],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

describe("AgentSession provider request transform", () => {
	let tempDir: string;
	let cwd: string;
	let agentDir: string;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-provider-request-transform-"));
		cwd = join(tempDir, "project");
		agentDir = join(tempDir, "agent");
		mkdirSync(cwd, { recursive: true });
		mkdirSync(agentDir, { recursive: true });
	});

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("forwards the final transform through createAgentSessionFromServices", async () => {
		const model = createModel();
		const authStorage = AuthStorage.create(join(agentDir, "auth.json"));
		await authStorage.modify(model.provider, async () => ({ type: "api_key", key: "test-api-key" }));
		const modelRegistry = await createModelRegistry(authStorage, join(agentDir, "models.json"));
		let sentPayload: unknown;
		let providerContext: object | undefined;
		modelRegistry.registerProvider(model.provider, {
			api: model.api,
			streamSimple: (requestModel, context, options) => {
				providerContext = context;
				const stream = createAssistantMessageEventStream();
				queueMicrotask(() => {
					void (async () => {
						const payload = { model: requestModel.id, messages: context.messages };
						const transformed = await options?.onPayload?.(payload, requestModel);
						sentPayload = transformed === undefined ? payload : transformed;
						stream.end(createAssistantMessage(requestModel));
					})();
				});
				return stream;
			},
		});
		const modelRuntime = getModelRuntime(modelRegistry);
		const services = await createAgentSessionServices({
			cwd,
			agentDir,
			modelRuntime,
			settingsManager: SettingsManager.inMemory(),
		});
		const transformProviderRequest: ProviderRequestTransform = (request) => {
			expect(request.context).toBe(providerContext);
			return { ...(request.payload as Record<string, unknown>), drop_message: { "2": [1] } };
		};
		const { session } = await createAgentSessionFromServices({
			services,
			sessionManager: SessionManager.inMemory(cwd),
			model,
			noTools: "all",
			transformProviderRequest,
		});

		try {
			await session.prompt("hello", { expandPromptTemplates: false });
			expect(sentPayload).toMatchObject({
				model: model.id,
				drop_message: { "2": [1] },
			});
			expect(session.messages.map((message) => message.role)).toEqual(["user", "assistant"]);
		} finally {
			session.dispose();
			modelRegistry.unregisterProvider(model.provider);
		}
	});
});

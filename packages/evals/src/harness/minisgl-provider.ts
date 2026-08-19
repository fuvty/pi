type JsonObject = Record<string, unknown>;

export type MiniSglContextRequestPayload = {
	model: string;
	messages: JsonObject[];
	tools: JsonObject[];
	enable_thinking: boolean | null;
	reasoning_effort: string | null;
};

export type MiniSglContextResult = {
	messages: JsonObject[];
	drop_message: Record<string, number[]> | null;
};

function isObject(value: unknown): value is JsonObject {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(value: unknown, name: string): string {
	if (typeof value !== "string" || value.length === 0) throw new Error(`${name} must be a non-empty string`);
	return value;
}

function requireObjectArray(value: unknown, name: string): JsonObject[] {
	if (!Array.isArray(value) || !value.every(isObject)) throw new Error(`${name} must be an array of objects`);
	return value.map((item) => ({ ...item }));
}

function normalizeTextOnlyContent(content: unknown, messageIndex: number): unknown {
	if (!Array.isArray(content)) return content;
	const text: string[] = [];
	for (const [partIndex, part] of content.entries()) {
		if (!isObject(part) || part.type !== "text" || typeof part.text !== "string") {
			throw new Error(
				`mini-sglang adapter only supports text message parts; messages[${messageIndex}].content[${partIndex}] is unsupported`,
			);
		}
		text.push(part.text);
	}
	return text.join("\n");
}

/**
 * mini-sglang currently accepts OpenAI chat message content as string/null,
 * while Pi emits text-only user content as an OpenAI content-part array.
 * Normalize that one wire-level incompatibility without changing Pi's
 * canonical session messages. Unsupported multimodal parts fail closed.
 */
export function adaptMiniSglRequestPayload(payload: unknown, systemPrompt?: string): unknown {
	if (!isObject(payload)) throw new Error("mini-sglang provider payload must be an object");
	if (!Array.isArray(payload.messages)) return payload;

	const messages = payload.messages.map((message, messageIndex) => {
		if (!isObject(message)) {
			throw new Error(`mini-sglang provider messages[${messageIndex}] must be an object`);
		}
		if (!("content" in message)) return message;
		return {
			...message,
			content:
				systemPrompt !== undefined && messageIndex === 0
					? systemPrompt
					: normalizeTextOnlyContent(message.content, messageIndex),
		};
	});
	if (systemPrompt !== undefined && messages[0]?.role !== "system") {
		throw new Error("mini-sglang Tau adapter requires the first message to be the system prompt");
	}

	return { ...payload, messages };
}

/** Extract the provider fields needed for exact external context rendering. */
export function readMiniSglContextRequestPayload(payload: unknown): MiniSglContextRequestPayload {
	if (!isObject(payload)) throw new Error("mini-sglang context payload must be an object");
	const reasoningEffort = payload.reasoning_effort;
	if (reasoningEffort !== undefined && reasoningEffort !== null && typeof reasoningEffort !== "string") {
		throw new Error("mini-sglang reasoning_effort must be a string or null");
	}
	const enableThinking = payload.enable_thinking;
	if (enableThinking !== undefined && enableThinking !== null && typeof enableThinking !== "boolean") {
		throw new Error("mini-sglang enable_thinking must be a boolean or null");
	}
	return {
		model: requireString(payload.model, "mini-sglang model"),
		messages: requireObjectArray(payload.messages, "mini-sglang messages"),
		tools: payload.tools === undefined ? [] : requireObjectArray(payload.tools, "mini-sglang tools"),
		enable_thinking: enableThinking ?? null,
		reasoning_effort: reasoningEffort ?? null,
	};
}

function validateDropSchedule(value: unknown, messageCount: number): Record<string, number[]> | null {
	if (value === null) return null;
	if (!isObject(value)) throw new Error("Contextualize drop_message must be an object or null");
	const schedule: Record<string, number[]> = {};
	for (const [triggerText, rawTargets] of Object.entries(value)) {
		if (!/^(0|[1-9]\d*)$/.test(triggerText))
			throw new Error("Contextualize drop trigger must be a non-negative integer");
		const trigger = Number(triggerText);
		if (!Number.isSafeInteger(trigger) || trigger >= messageCount) {
			throw new Error("Contextualize drop trigger is outside wire messages");
		}
		if (!Array.isArray(rawTargets)) throw new Error("Contextualize drop targets must be an array");
		const targets = rawTargets.map((target) => {
			if (!Number.isSafeInteger(target) || (target as number) < 0 || (target as number) > trigger) {
				throw new Error("Contextualize drop target is invalid");
			}
			return target as number;
		});
		schedule[triggerText] = targets;
	}
	return schedule;
}

/** Apply one validated decision without mutating Pi's provider payload or session history. */
export function applyMiniSglContextResult(payload: unknown, result: unknown): unknown {
	if (!isObject(payload)) throw new Error("mini-sglang provider payload must be an object");
	if (!isObject(result)) throw new Error("Contextualize result must be an object");
	const messages = requireObjectArray(result.messages, "Contextualize messages");
	if (messages.length === 0) throw new Error("Contextualize messages must be non-empty");
	const dropMessage = validateDropSchedule(result.drop_message, messages.length);
	const { drop_message: _ignoredDropMessage, ...base } = payload;
	return {
		...base,
		messages,
		...(dropMessage === null ? {} : { drop_message: dropMessage }),
	};
}

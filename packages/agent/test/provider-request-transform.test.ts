import { type Api, type AssistantMessage, createAssistantMessageEventStream, type Model } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import { Agent, type StreamFn } from "../src/index.ts";

function createModel(): Model<Api> {
	return {
		id: "request-transform-model",
		name: "Request Transform Model",
		api: "openai-completions",
		provider: "request-transform-provider",
		baseUrl: "https://provider.invalid/v1",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 4096,
	};
}

function createDoneStream(model: Model<Api>) {
	const stream = createAssistantMessageEventStream();
	const message: AssistantMessage = {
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
	stream.end(message);
	return stream;
}

describe("provider request transforms", () => {
	it("runs the final transform after onPayload with the exact model context", async () => {
		const model = createModel();
		const order: string[] = [];
		let sentPayload: unknown;
		let providerContext: Parameters<StreamFn>[1] | undefined;
		let transformContext: Parameters<StreamFn>[1] | undefined;
		let transformSignal: AbortSignal | undefined;
		const streamFn: StreamFn = async (requestModel, context, options) => {
			providerContext = context;
			const payload = { stage: "provider" };
			const transformed = await options?.onPayload?.(payload, requestModel);
			sentPayload = transformed === undefined ? payload : transformed;
			return createDoneStream(requestModel);
		};
		const agent = new Agent({
			initialState: { model, systemPrompt: "system" },
			streamFn,
			onPayload: (payload) => {
				order.push("onPayload");
				return { ...(payload as Record<string, unknown>), extension: true };
			},
			transformProviderRequest: (request, signal) => {
				order.push("transformProviderRequest");
				transformContext = request.context;
				transformSignal = signal;
				expect(request.model).toBe(model);
				expect(request.payload).toEqual({ stage: "provider", extension: true });
				return { ...(request.payload as Record<string, unknown>), contextDelivery: true };
			},
		});

		await agent.prompt("hello");

		expect(order).toEqual(["onPayload", "transformProviderRequest"]);
		expect(transformContext).toBe(providerContext);
		expect(transformContext?.systemPrompt).toBe("system");
		expect(transformContext?.messages).toHaveLength(1);
		expect(transformSignal).toBeInstanceOf(AbortSignal);
		expect(sentPayload).toEqual({ stage: "provider", extension: true, contextDelivery: true });
		expect(agent.state.messages.map((message) => message.role)).toEqual(["user", "assistant"]);
	});

	it("fails closed before provider send when the final transform rejects", async () => {
		const model = createModel();
		let providerSent = false;
		const streamFn: StreamFn = async (requestModel, _context, options) => {
			await options?.onPayload?.({ stage: "provider" }, requestModel);
			providerSent = true;
			return createDoneStream(requestModel);
		};
		const agent = new Agent({
			initialState: { model },
			streamFn,
			transformProviderRequest: async () => {
				throw new Error("context delivery failed");
			},
		});

		await agent.prompt("hello");

		expect(providerSent).toBe(false);
		const lastMessage = agent.state.messages.at(-1);
		expect(lastMessage?.role).toBe("assistant");
		if (lastMessage?.role !== "assistant") throw new Error("expected assistant failure message");
		expect(lastMessage.stopReason).toBe("error");
		expect(lastMessage.errorMessage).toBe("context delivery failed");
	});
});

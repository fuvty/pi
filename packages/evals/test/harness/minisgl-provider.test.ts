import { describe, expect, it } from "vitest";
import {
	adaptMiniSglRequestPayload,
	applyMiniSglContextResult,
	readMiniSglContextRequestPayload,
} from "../../src/harness/minisgl-provider.ts";

describe("adaptMiniSglRequestPayload", () => {
	it("normalizes text and restores the canonical system prompt", () => {
		const payload = {
			model: "test-model",
			messages: [
				{ role: "system", content: "system\nCurrent working directory: workspace" },
				{
					role: "user",
					content: [
						{ type: "text", text: "first" },
						{ type: "text", text: "second" },
					],
				},
				{ role: "assistant", content: null, tool_calls: [{ id: "call-1" }] },
			],
		};

		const adapted = adaptMiniSglRequestPayload(payload, "system");

		expect(adapted).toEqual({
			...payload,
			messages: [
				{ role: "system", content: "system" },
				{ role: "user", content: "first\nsecond" },
				payload.messages[2],
			],
		});
		expect(payload.messages[1].content).toEqual([
			{ type: "text", text: "first" },
			{ type: "text", text: "second" },
		]);
	});

	it("round-trips the context boundary without mutating the Pi payload", () => {
		const payload = {
			model: "test-model",
			messages: [
				{ role: "system", content: "policy" },
				{ role: "user", content: "hello" },
			],
			tools: [{ type: "function", function: { name: "lookup" } }],
			reasoning_effort: "high",
		};
		const request = readMiniSglContextRequestPayload(payload);
		expect(request).toEqual({
			model: "test-model",
			messages: payload.messages,
			tools: payload.tools,
			enable_thinking: null,
			reasoning_effort: "high",
		});
		expect(request.messages).not.toBe(payload.messages);
		const wireMessages = [...payload.messages, { role: "user", content: "[COMPRESSED CONTEXT]" }];
		const adapted = applyMiniSglContextResult(payload, {
			messages: wireMessages,
			drop_message: { "2": [1] },
		});
		expect(adapted).toEqual({
			...payload,
			messages: wireMessages,
			drop_message: { "2": [1] },
		});
		expect(payload.messages).toHaveLength(2);
	});

	it("fails closed on unsupported content and malformed schedules", () => {
		expect(() =>
			adaptMiniSglRequestPayload({
				messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png" } }] }],
			}),
		).toThrow("only supports text message parts");
		expect(() =>
			applyMiniSglContextResult(
				{ model: "model", messages: [{ role: "user", content: "hello" }] },
				{ messages: [{ role: "user", content: "hello" }], drop_message: { "1": [] } },
			),
		).toThrow("trigger is outside wire messages");
	});
});

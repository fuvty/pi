import { describe, expect, it } from "vitest";
import {
	adaptMiniSglRequestPayload,
	applyMiniSglContextResult,
	readMiniSglContextRequestPayload,
} from "../../src/harness/minisgl-provider.ts";

describe("adaptMiniSglRequestPayload", () => {
	it("normalizes text-only content arrays without mutating the Pi payload", () => {
		const payload = {
			model: "test-model",
			messages: [
				{ role: "system", content: "system" },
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

		const adapted = adaptMiniSglRequestPayload(payload);

		expect(adapted).toEqual({
			...payload,
			messages: [payload.messages[0], { role: "user", content: "first\nsecond" }, payload.messages[2]],
		});
		expect(payload.messages[1].content).toEqual([
			{ type: "text", text: "first" },
			{ type: "text", text: "second" },
		]);
	});

	it("leaves completion payloads without messages unchanged", () => {
		const payload = { model: "model", prompt: "hello" };
		expect(adaptMiniSglRequestPayload(payload)).toBe(payload);
	});

	it("replaces Pi's decorated system prompt at the Tau wire boundary", () => {
		const adapted = adaptMiniSglRequestPayload(
			{
				messages: [
					{ role: "system", content: "Tau prompt\nCurrent working directory: workspace" },
					{ role: "user", content: [{ type: "text", text: "hello" }] },
				],
			},
			"Tau prompt",
		);
		expect(adapted).toEqual({
			messages: [
				{ role: "system", content: "Tau prompt" },
				{ role: "user", content: "hello" },
			],
		});
	});

	it("fails closed for image or unknown content parts", () => {
		expect(() =>
			adaptMiniSglRequestPayload({
				messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png" } }] }],
			}),
		).toThrow("only supports text message parts");
	});

	it("extracts exact Harmony-affecting context fields", () => {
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
		expect(
			readMiniSglContextRequestPayload({
				...payload,
				enable_thinking: false,
				reasoning_effort: null,
				tools: undefined,
			}),
		).toMatchObject({ enable_thinking: false, reasoning_effort: null, tools: [] });
	});

	it("applies a validated decision without mutating Pi's payload", () => {
		const payload = {
			model: "test-model",
			messages: [
				{ role: "system", content: "policy" },
				{ role: "user", content: "old" },
			],
			stream: true,
			drop_message: { "1": [0] },
		};
		const wireMessages = [...payload.messages, { role: "user", content: "[COMPRESSED CONTEXT]" }];
		const adapted = applyMiniSglContextResult(payload, {
			messages: wireMessages,
			drop_message: { "2": [1] },
		});
		expect(adapted).toEqual({
			model: payload.model,
			messages: wireMessages,
			stream: true,
			drop_message: { "2": [1] },
		});
		expect(payload.messages).toHaveLength(2);
		expect(payload.drop_message).toEqual({ "1": [0] });
		expect(applyMiniSglContextResult(payload, { messages: payload.messages, drop_message: null })).not.toHaveProperty(
			"drop_message",
		);
	});

	it("rejects malformed context requests and decisions", () => {
		const validPayload = {
			model: "model",
			messages: [{ role: "user", content: "hello" }],
		};
		const invalidRequests: Array<[unknown, string]> = [
			[null, "must be an object"],
			[{ ...validPayload, model: "" }, "model must be a non-empty string"],
			[{ ...validPayload, messages: ["bad"] }, "messages must be an array of objects"],
			[{ ...validPayload, tools: ["bad"] }, "tools must be an array of objects"],
			[{ ...validPayload, reasoning_effort: 1 }, "reasoning_effort must be a string or null"],
			[{ ...validPayload, enable_thinking: "yes" }, "enable_thinking must be a boolean or null"],
		];
		for (const [value, message] of invalidRequests) {
			expect(() => readMiniSglContextRequestPayload(value)).toThrow(message);
		}

		const invalidResults: Array<[unknown, string]> = [
			[null, "result must be an object"],
			[{ messages: [], drop_message: null }, "messages must be non-empty"],
			[{ messages: ["bad"], drop_message: null }, "messages must be an array of objects"],
			[{ messages: validPayload.messages, drop_message: [] }, "drop_message must be an object or null"],
			[{ messages: validPayload.messages, drop_message: { bad: [] } }, "trigger must be a non-negative integer"],
			[{ messages: validPayload.messages, drop_message: { "1": [] } }, "trigger is outside wire messages"],
			[{ messages: validPayload.messages, drop_message: { "0": "bad" } }, "targets must be an array"],
			[{ messages: validPayload.messages, drop_message: { "0": [-1] } }, "target is invalid"],
		];
		for (const [result, message] of invalidResults) {
			expect(() => applyMiniSglContextResult(validPayload, result)).toThrow(message);
		}
		expect(() => applyMiniSglContextResult(null, {})).toThrow("payload must be an object");
	});
});

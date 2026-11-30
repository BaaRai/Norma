package llm

import "testing"

// Without a top-level cache_control the API caches nothing past the system
// prompt, so every turn of an agent loop pays full input price for the whole
// history again (and with no DynamicBoundary, for tools and system too).
func TestAnthropicSendsTopLevelCacheControl(t *testing.T) {
	stub := sse(`data: {"type":"message_stop"}`, ``)
	req := CompletionRequest{Messages: []Message{UserText("hi")}}
	_, m := captureReq(t, Config{Format: FormatAnthropic}, req, stub)
	cc, ok := m["cache_control"].(map[string]any)
	if !ok || cc["type"] != "ephemeral" {
		t.Fatalf("want top-level cache_control {type: ephemeral}, got %v", m["cache_control"])
	}
	if _, ok := cc["ttl"]; ok {
		t.Fatalf("auto cache must keep the default 5m TTL so it matches the system breakpoint, got %v", cc)
	}
}

func TestAnthropicDisableAutoCacheOmitsField(t *testing.T) {
	stub := sse(`data: {"type":"message_stop"}`, ``)
	req := CompletionRequest{Messages: []Message{UserText("hi")}}
	_, m := captureReq(t, Config{Format: FormatAnthropic, DisableAutoCache: true}, req, stub)
	if v, ok := m["cache_control"]; ok {
		t.Fatalf("DisableAutoCache must omit cache_control, got %v", v)
	}
}

// The OpenAI wire format has no cache_control; the field must never leak there.
func TestOpenAIRequestHasNoCacheControl(t *testing.T) {
	stub := sse(`data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`, `data: [DONE]`, ``)
	req := CompletionRequest{Messages: []Message{UserText("hi")}}
	_, m := captureReq(t, Config{Format: FormatOpenAI}, req, stub)
	if v, ok := m["cache_control"]; ok {
		t.Fatalf("OpenAI request must not carry cache_control, got %v", v)
	}
}

// A one-shot request whose prompt is never sent again (a compaction summary)
// would pay the cache-write premium on its whole prompt and never read it back.
func TestAnthropicPerRequestNoAutoCacheOmitsField(t *testing.T) {
	stub := sse(`data: {"type":"message_stop"}`, ``)
	req := CompletionRequest{Messages: []Message{UserText("hi")}, NoAutoCache: true}
	_, m := captureReq(t, Config{Format: FormatAnthropic}, req, stub)
	if v, ok := m["cache_control"]; ok {
		t.Fatalf("NoAutoCache must omit cache_control, got %v", v)
	}
}

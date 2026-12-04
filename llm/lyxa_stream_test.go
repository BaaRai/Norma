package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func lyxaProvider(t *testing.T, h http.HandlerFunc) Provider {
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	p, err := NewProvider(Config{Format: FormatOpenAI, BaseURL: srv.URL, Model: "m", APIKey: "x", MaxRetries: -1})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func sseBody(w http.ResponseWriter, frames ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, f := range frames {
		fmt.Fprintf(w, "data: %s\n\n", f)
	}
	w.(http.Flusher).Flush()
}

func lyxaCollect(p Provider) (evs []StreamEvent, err error) {
	for ev, e := range p.Stream(context.Background(), CompletionRequest{Messages: []Message{UserText("x")}, MaxTokens: 8}) {
		if e != nil {
			return evs, e
		}
		evs = append(evs, ev)
	}
	return evs, nil
}

const tcFrame = `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":%d,"id":%q,"type":"function","function":{"name":"T","arguments":%q}}]}}]}`

func TestLYXAStreamTruncatedIsError(t *testing.T) {
	p := lyxaProvider(t, func(w http.ResponseWriter, _ *http.Request) {
		sseBody(w, fmt.Sprintf(tcFrame, 0, "c1", `{"q":"x`)) // no finish_reason, no [DONE]
	})
	evs, err := lyxaCollect(p)
	if !errors.Is(err, ErrStreamTruncated) {
		t.Fatalf("err=%v, want ErrStreamTruncated", err)
	}
	for _, ev := range evs {
		if ev.Type == SEMessageStop {
			t.Fatal("message_stop emitted for a truncated stream")
		}
	}
}

func TestLYXAStreamCompleteWithFinishReasonOrDone(t *testing.T) {
	for name, frames := range map[string][]string{
		"finish_reason, no [DONE]": {fmt.Sprintf(tcFrame, 0, "c1", `{"q":"x"}`), `{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`},
		"[DONE], no finish_reason": {fmt.Sprintf(tcFrame, 0, "c1", `{"q":"x"}`), "[DONE]"},
	} {
		frames := frames
		p := lyxaProvider(t, func(w http.ResponseWriter, _ *http.Request) { sseBody(w, frames...) })
		evs, err := lyxaCollect(p)
		if err != nil || len(evs) == 0 || evs[len(evs)-1].Type != SEMessageStop {
			t.Errorf("%s: err=%v last=%v", name, err, evs)
		}
	}
}

func TestLYXAStreamMalformedFrameIsError(t *testing.T) {
	p := lyxaProvider(t, func(w http.ResponseWriter, _ *http.Request) {
		sseBody(w, `{"choices":[{"index":0,"delta":{"content":"a"}}`, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, "[DONE]")
	})
	if _, err := lyxaCollect(p); !errors.Is(err, ErrMalformedStreamFrame) {
		t.Fatalf("err=%v, want ErrMalformedStreamFrame", err)
	}
}

func TestLYXAStreamDuplicateIDsMadeUnique(t *testing.T) {
	p := lyxaProvider(t, func(w http.ResponseWriter, _ *http.Request) {
		sseBody(w, fmt.Sprintf(tcFrame, 0, "dup", `{"q":"a"}`), fmt.Sprintf(tcFrame, 1, "dup", `{"q":"b"}`),
			fmt.Sprintf(tcFrame, 2, "other", `{"q":"c"}`), `{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`, "[DONE]")
	})
	evs, err := lyxaCollect(p)
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, ev := range evs {
		if ev.Type == SEToolUseStart {
			ids = append(ids, ev.ToolID)
		}
	}
	if strings.Join(ids, ",") != "dup,dup#2,other" {
		t.Fatalf("ids=%v, want [dup dup#2 other]", ids)
	}
}

func TestLYXAReasoningNonStringTolerated(t *testing.T) {
	for _, v := range []string{`42`, `{"x":1}`, `[1]`, `true`, `null`} {
		raw := `{"choices":[{"index":0,"message":{"role":"assistant","reasoning_content":` + v +
			`,"content":"ok","tool_calls":[{"id":"c1","type":"function","function":{"name":"T","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`
		msg, _, _, err := parseOpenAIResponse([]byte(raw))
		if err != nil {
			t.Errorf("reasoning %s: %v", v, err)
			continue
		}
		var think string
		for _, b := range msg.Content {
			think += b.Thinking
		}
		if think != "" || msg.Text() != "ok" || len(msg.ToolUses()) != 1 {
			t.Errorf("reasoning %s: thinking=%q text=%q uses=%d", v, think, msg.Text(), len(msg.ToolUses()))
		}
	}
	// valid string reasoning still kept
	msg, _, _, err := parseOpenAIResponse([]byte(`{"choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"r","content":"ok"},"finish_reason":"stop"}]}`))
	if err != nil || msg.Content[0].Thinking != "r" {
		t.Errorf("string reasoning lost: %v %+v", err, msg.Content)
	}
	// structurally malformed response still rejected
	if _, _, _, err := parseOpenAIResponse([]byte(`{"choices":[{"message":"nope"}]}`)); err == nil {
		t.Error("structurally malformed response accepted")
	}
}

func TestLYXASanitizeDuplicateHistory(t *testing.T) {
	msgs := []oaMessage{
		{Role: "user", Content: "x"},
		{Role: "assistant", ToolCalls: []oaToolCall{{ID: "a"}, {ID: "a"}, {ID: "b"}}},
		{Role: "tool", ToolCallID: "a", Content: "r1"}, {Role: "tool", ToolCallID: "a", Content: "r1-dup"},
		{Role: "tool", ToolCallID: "b", Content: "r2"}, {Role: "tool", ToolCallID: "zzz", Content: "orphan"},
	}
	out := sanitizeOpenAIMessages(msgs, false)
	var calls, results []string
	for _, m := range out {
		for _, tc := range m.ToolCalls {
			calls = append(calls, tc.ID)
		}
		if m.Role == "tool" {
			results = append(results, m.ToolCallID+"="+m.Content)
		}
	}
	if strings.Join(calls, ",") != "a,b" || strings.Join(results, ",") != "a=r1,b=r2" {
		t.Fatalf("calls=%v results=%v", calls, results)
	}
}

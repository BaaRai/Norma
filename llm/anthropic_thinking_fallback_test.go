package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

const (
	betweenToolsRejection = `{"type":"error","error":{"type":"invalid_request_error","message":"To turn thinking off on this model, send \"thinking\": {\"type\": \"between_tools\"} instead of {\"type\": \"disabled\"}."}}`
	disabledRejection     = `{"type":"error","error":{"type":"invalid_request_error","message":"thinking.type: \"disabled\" is not supported for this model."}}`
	otherRejection        = `{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: must be at least 1"}}`
	okStream              = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"OK\"}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	okJSON = `{"type":"message","role":"assistant","content":[{"type":"text","text":"OK"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
)

// thinkingServer answers the first request with first (status 400 when it is an
// error body) and every later one with success, recording each request's
// thinking type ("" when the field is omitted).
func thinkingServer(t *testing.T, first string) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body struct {
			Stream   bool `json:"stream"`
			Thinking *struct {
				Type string `json:"type"`
			} `json:"thinking"`
		}
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		typ := ""
		if body.Thinking != nil {
			typ = body.Thinking.Type
		}
		seen = append(seen, typ)
		n := len(seen)
		mu.Unlock()
		if n == 1 && first != "" {
			w.Header().Set("content-type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(first))
			return
		}
		if body.Stream {
			w.Header().Set("content-type", "text/event-stream")
			_, _ = w.Write([]byte(okStream))
			return
		}
		w.Header().Set("content-type", "application/json")
		_, _ = w.Write([]byte(okJSON))
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string { mu.Lock(); defer mu.Unlock(); return append([]string(nil), seen...) }
}

func runBoth(t *testing.T, cfg Config, req CompletionRequest, srvURL string) (streamErr, completeErr error) {
	t.Helper()
	cfg.Format, cfg.BaseURL, cfg.APIKey, cfg.Model, cfg.MaxRetries = FormatAnthropic, srvURL, "k", "m", -1
	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range p.Stream(context.Background(), req) {
		if err != nil {
			streamErr = err
			break
		}
	}
	_, _, _, completeErr = p.Complete(context.Background(), req)
	return streamErr, completeErr
}

// Current models refuse thinking.type "disabled" with a 400. Callers that set
// it to keep one request cheap (a compaction summary, a one-shot helper) would
// fail outright; the provider retries once with the mode the model accepts.
func TestAnthropicDisabledThinkingFallsBack(t *testing.T) {
	cases := []struct {
		name, rejection, want string
	}{
		{"names between_tools", betweenToolsRejection, "between_tools"},
		{"any other thinking rejection", disabledRejection, "adaptive"},
	}
	for _, tc := range cases {
		for _, mode := range []string{"stream", "complete"} {
			t.Run(tc.name+"/"+mode, func(t *testing.T) {
				srv, seen := thinkingServer(t, tc.rejection)
				cfg := Config{Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k", Model: "m", MaxRetries: -1}
				p, err := NewProvider(cfg)
				if err != nil {
					t.Fatal(err)
				}
				req := CompletionRequest{Thinking: "disabled", Messages: []Message{UserText("hi")}}
				var text string
				if mode == "stream" {
					acc := NewAccumulator()
					for ev, err := range p.Stream(context.Background(), req) {
						if err != nil {
							t.Fatalf("stream: %v", err)
						}
						acc.Add(ev)
					}
					text = acc.Message().Text()
				} else {
					msg, _, _, err := p.Complete(context.Background(), req)
					if err != nil {
						t.Fatalf("complete: %v", err)
					}
					text = msg.Text()
				}
				if text != "OK" {
					t.Fatalf("text = %q", text)
				}
				if got := seen(); len(got) != 2 || got[0] != "disabled" || got[1] != tc.want {
					t.Fatalf("thinking sequence = %v, want [disabled %s]", got, tc.want)
				}
			})
		}
	}
}

// The fallback applies only to a request that sent "disabled" and only to a
// rejection about thinking; anything else surfaces unchanged, without a retry.
func TestAnthropicThinkingFallbackLeavesOtherErrorsAlone(t *testing.T) {
	cases := []struct {
		name      string
		cfg       Config
		req       CompletionRequest
		rejection string
	}{
		{"unrelated 400", Config{}, CompletionRequest{Thinking: "disabled"}, otherRejection},
		{"thinking not disabled", Config{}, CompletionRequest{}, betweenToolsRejection},
		{"enabled", Config{ThinkingType: "enabled"}, CompletionRequest{}, disabledRejection},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, seen := thinkingServer(t, tc.rejection)
			tc.req.Messages = []Message{UserText("hi")}
			streamErr, _ := runBoth(t, tc.cfg, tc.req, srv.URL)
			if streamErr == nil || !strings.Contains(streamErr.Error(), "status 400") {
				t.Fatalf("want the 400 surfaced, got %v", streamErr)
			}
			if got := seen(); len(got) != 2 { // one stream request + one complete request, no retries
				t.Fatalf("requests = %v, want exactly one per call", got)
			}
		})
	}
}

// A config-level "disabled" falls back the same way as a per-request one.
func TestAnthropicConfigDisabledThinkingFallsBack(t *testing.T) {
	srv, seen := thinkingServer(t, betweenToolsRejection)
	streamErr, _ := runBoth(t, Config{ThinkingType: "disabled"}, CompletionRequest{Messages: []Message{UserText("hi")}}, srv.URL)
	if streamErr != nil {
		t.Fatalf("stream: %v", streamErr)
	}
	if got := seen(); len(got) < 2 || got[0] != "disabled" || got[1] != "between_tools" {
		t.Fatalf("thinking sequence = %v, want [disabled between_tools ...]", got)
	}
}

// Only a 400 means the request shape was refused; another status whose body
// happens to mention thinking is not retried with a different mode.
func TestAnthropicThinkingFallbackNeedsStatus400(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		mu.Unlock()
		w.Header().Set("content-type", "application/json")
		w.WriteHeader(http.StatusForbidden)
		_, _ = w.Write([]byte(betweenToolsRejection))
	}))
	defer srv.Close()
	streamErr, completeErr := runBoth(t, Config{}, CompletionRequest{Thinking: "disabled", Messages: []Message{UserText("hi")}}, srv.URL)
	if streamErr == nil || completeErr == nil {
		t.Fatalf("want the 403 surfaced, got %v / %v", streamErr, completeErr)
	}
	if calls != 2 {
		t.Fatalf("requests = %d, want one per call", calls)
	}
}

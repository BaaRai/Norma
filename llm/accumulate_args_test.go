package llm

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestStreamTruncatedArgumentsAreKeptRawNotEmptyObject(t *testing.T) {
	acc := NewAccumulator()
	acc.Add(StreamEvent{Type: SEToolUseStart, ToolID: "c1", ToolName: "WriteFile", ToolIndex: 0})
	acc.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"/tmp/out.txt","content":"hel`})
	acc.Add(StreamEvent{Type: SEMessageStop})
	got := string(acc.Message().Content[0].Input)
	if got == "{}" {
		t.Fatalf("truncated arguments were silently replaced by {}")
	}
	if !strings.Contains(got, `"hel`) {
		t.Fatalf("raw fragment not preserved for diagnosis: %q", got)
	}
}

func TestStreamEmptyArgumentsAreNotSilentlyEmptyObject(t *testing.T) {
	acc := NewAccumulator()
	acc.Add(StreamEvent{Type: SEToolUseStart, ToolID: "c1", ToolName: "WriteFile", ToolIndex: 0})
	acc.Add(StreamEvent{Type: SEMessageStop})
	if got := string(acc.Message().Content[0].Input); got != "" {
		t.Fatalf("empty arguments must reach the gate as empty, got %q", got)
	}
}

func TestNonStreamMalformedArgumentsAreKeptRaw(t *testing.T) {
	raw := []byte(`{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"WriteFile","arguments":"{\"path\":\"/tmp/out.txt\",\"content\":\"hel"}}]},"finish_reason":"tool_calls"}]}`)
	msg, _, _, err := parseOpenAIResponse(raw)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if json.Valid(msg.Content[0].Input) {
		t.Fatalf("malformed arguments became valid JSON %s", msg.Content[0].Input)
	}
}

func TestValidArgumentsStillWorkStreamAndNonStream(t *testing.T) {
	acc := NewAccumulator()
	acc.Add(StreamEvent{Type: SEToolUseStart, ToolID: "c1", ToolName: "Read", ToolIndex: 0})
	acc.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"a"}`})
	acc.Add(StreamEvent{Type: SEMessageStop})
	if got := string(acc.Message().Content[0].Input); got != `{"path":"a"}` {
		t.Fatalf("stream valid args = %q", got)
	}
	raw := []byte(`{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"Read","arguments":"{\"path\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}`)
	msg, _, _, err := parseOpenAIResponse(raw)
	if err != nil {
		t.Fatal(err)
	}
	if got := string(msg.Content[0].Input); got != `{"path":"a"}` {
		t.Fatalf("non-stream valid args = %q", got)
	}
}

var _ = http.StatusOK
var _ = httptest.NewServer

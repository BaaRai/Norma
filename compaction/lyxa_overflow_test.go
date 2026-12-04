package compaction

import (
	"errors"
	"testing"
)

// LYXA regression: exact overflow texts of the local stack.
func TestLYXAIsOverflowLocalStack(t *testing.T) {
	yes := []string{
		`openai: status 400: {"error":{"message":"the request exceeds the available context size, try increasing it"}}`, // llama-server
		`openai: status 400: {"error":{"message":"the input length exceeds the context length"}}`,                       // Ollama
		"prompt is too long", "status 413",
	}
	no := []string{"openai: status 500: boom", "unexpected EOF", "context canceled", "openai: status 400: invalid tool schema"}
	for _, s := range yes {
		if !IsOverflow(errors.New(s)) {
			t.Errorf("not classified as overflow: %q", s)
		}
	}
	for _, s := range no {
		if IsOverflow(errors.New(s)) {
			t.Errorf("wrongly classified as overflow: %q", s)
		}
	}
}

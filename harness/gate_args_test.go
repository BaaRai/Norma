package harness

import (
	"encoding/json"
	"strings"
	"testing"
)

// Empty and malformed arguments are rejected with an explicit error for an
// ordinary tool, and Run is never reached.
func TestGateRejectsEmptyArgumentsForOrdinaryTool(t *testing.T) {
	var got json.RawMessage
	res := execWith(t, recordingSpec("Ordinary", false, &got), ``)
	if !res.IsError || !strings.Contains(res.Content[0].Text, "empty tool arguments") {
		t.Fatalf("result = %+v, want explicit empty-arguments error", res)
	}
	if got != nil {
		t.Fatal("Run reached with empty arguments")
	}
}

func TestGateRejectsTruncatedArgumentsForOrdinaryTool(t *testing.T) {
	var got json.RawMessage
	res := execWith(t, recordingSpec("Ordinary", false, &got), `{"content":"hel`)
	if !res.IsError || !strings.Contains(res.Content[0].Text, "invalid tool input") {
		t.Fatalf("result = %+v, want explicit invalid-input error", res)
	}
	if got != nil {
		t.Fatal("Run reached with truncated arguments")
	}
}

// RawInput tools keep the opt-out: empty and malformed bytes reach Run verbatim.
func TestGateRawInputToolStillReceivesEmptyAndMalformed(t *testing.T) {
	for _, in := range []string{``, `{"content":"hel`} {
		var got json.RawMessage
		res := execWith(t, recordingSpec("Lenient", true, &got), in)
		if res.IsError {
			t.Fatalf("RawInput tool rejected %q: %q", in, res.Content[0].Text)
		}
		if string(got) != in {
			t.Fatalf("Run got %q, want %q verbatim", got, in)
		}
	}
}

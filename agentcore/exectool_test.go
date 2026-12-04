package agentcore

import (
	"context"
	"encoding/json"
	"iter"
	"testing"

	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// Options.ExecTool reaches the loop: the host fulfils the call and the tool
// itself does not run.
func TestSessionExecTool(t *testing.T) {
	turns := [][]llm.StreamEvent{toolTurn("e1", "echo", `{"msg":"hi"}`), textTurn("done")}
	var n int
	callModel := func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		evs := turns[n]
		n++
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, e := range evs {
				if !yield(e, nil) {
					return
				}
			}
		}
	}
	var hostSaw string
	sess := NewSession(Options{
		SystemPrompt:   []string{"sys"},
		Tools:          []tool.CoreTool{deferredEcho()},
		PermissionMode: permission.ModeBypass,
		Deps:           harness.QueryDeps{CallModel: callModel},
		ExecTool: func(_ context.Context, name string, in json.RawMessage, _ *tool.ToolContext) (tool.Result, bool) {
			hostSaw = name + " " + string(in)
			return tool.Text("from host"), true
		},
	})
	var results []llm.ContentBlock
	for ev, err := range sess.Prompt(context.Background(), "echo hi") {
		if err != nil {
			t.Fatalf("err: %v", err)
		}
		if ev.Kind == harness.KindToolResult {
			results = append(results, *ev.ToolResult)
		}
	}
	if hostSaw != `echo {"msg":"hi"}` {
		t.Fatalf("host saw %q", hostSaw)
	}
	if len(results) != 1 || results[0].IsError || results[0].Content[0].Text != "from host" {
		t.Fatalf("results = %+v", results)
	}
}

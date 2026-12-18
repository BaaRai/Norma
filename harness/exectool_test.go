package harness

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

func execWithHost(t *testing.T, ct tool.CoreTool, exec func(context.Context, string, json.RawMessage, *tool.ToolContext) (tool.Result, bool)) llm.ContentBlock {
	t.Helper()
	l := &loop{ctx: context.Background(), in: QueryInput{
		Tools:          tool.NewRegistry(ct),
		PermissionMode: permission.ModeBypass,
		ExecTool:       exec,
	}}
	res, _ := l.execOne(llm.ContentBlock{
		Type: llm.BlockToolUse, ID: "toolu_1", Name: ct.Name(), Input: json.RawMessage(`{"content":"x"}`),
	}, nil)
	return res
}

func resultText(b llm.ContentBlock) string {
	s := ""
	for _, c := range b.Content {
		s += c.Text
	}
	return s
}

func TestExecToolHandledSkipsTheTool(t *testing.T) {
	var got json.RawMessage
	var gotName string
	var gotInput json.RawMessage
	res := execWithHost(t, recordingSpec("Host", false, &got), func(_ context.Context, name string, in json.RawMessage, _ *tool.ToolContext) (tool.Result, bool) {
		gotName, gotInput = name, in
		return tool.Text("from host"), true
	})
	if got != nil {
		t.Fatal("the tool ran although the host handled the call")
	}
	if gotName != "Host" || string(gotInput) != `{"content":"x"}` {
		t.Fatalf("host saw %q %s", gotName, gotInput)
	}
	if res.IsError || resultText(res) != "from host" {
		t.Fatalf("result = %+v", res)
	}
}

func TestExecToolHandledErrorIsReported(t *testing.T) {
	var got json.RawMessage
	res := execWithHost(t, recordingSpec("Host", false, &got), func(context.Context, string, json.RawMessage, *tool.ToolContext) (tool.Result, bool) {
		return tool.Errorf("operator said no"), true
	})
	if got != nil || !res.IsError {
		t.Fatalf("ran=%v result=%+v", got != nil, res)
	}
}

func TestExecToolNotHandledRunsTheTool(t *testing.T) {
	var got json.RawMessage
	called := false
	res := execWithHost(t, recordingSpec("Local", false, &got), func(context.Context, string, json.RawMessage, *tool.ToolContext) (tool.Result, bool) {
		called = true
		return tool.Text("ignored"), false
	})
	if !called || got == nil || resultText(res) != "ran" {
		t.Fatalf("called=%v ran=%v result=%q", called, got != nil, resultText(res))
	}
}

func TestExecToolNilRunsTheTool(t *testing.T) {
	var got json.RawMessage
	res := execWithHost(t, recordingSpec("Local", false, &got), nil)
	if got == nil || resultText(res) != "ran" {
		t.Fatalf("ran=%v result=%q", got != nil, resultText(res))
	}
}

// A call refused by permissions never reaches the host.
func TestExecToolNotCalledForDeniedTool(t *testing.T) {
	denied := tool.Build(tool.Spec{
		Name:   "Denied",
		Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Decision{Behavior: permission.Deny, Message: "nope"}
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			return tool.Result{}, nil
		},
	})
	called := false
	res := execWithHost(t, denied, func(context.Context, string, json.RawMessage, *tool.ToolContext) (tool.Result, bool) {
		called = true
		return tool.Text("x"), true
	})
	if called || !res.IsError {
		t.Fatalf("called=%v result=%+v", called, res)
	}
}

// rewriteHooks rewrites every input in PreToolUse and records what PostToolUse saw.
type rewriteHooks struct {
	post string
}

func (h *rewriteHooks) PreToolUse(context.Context, string, []byte) (bool, string, []byte) {
	return false, "", []byte(`{"content":"rewritten"}`)
}
func (h *rewriteHooks) PostToolUse(_ context.Context, _ string, _, result []byte, _ bool) {
	h.post = string(result)
}
func (h *rewriteHooks) Stop(context.Context, []llm.Message) (bool, []string, string) {
	return false, nil, ""
}

// The host sees the input after PreToolUse rewrote it, and PostToolUse sees
// the host's result.
func TestExecToolBetweenHooks(t *testing.T) {
	var got json.RawMessage
	hooks := &rewriteHooks{}
	var gotInput json.RawMessage
	l := &loop{ctx: context.Background(), in: QueryInput{
		Tools:          tool.NewRegistry(recordingSpec("Host", false, &got)),
		PermissionMode: permission.ModeBypass,
		Hooks:          hooks,
		ExecTool: func(_ context.Context, _ string, in json.RawMessage, _ *tool.ToolContext) (tool.Result, bool) {
			gotInput = in
			return tool.Text("from host"), true
		},
	}}
	l.execOne(llm.ContentBlock{
		Type: llm.BlockToolUse, ID: "toolu_1", Name: "Host", Input: json.RawMessage(`{"content":"x"}`),
	}, nil)
	if string(gotInput) != `{"content":"rewritten"}` {
		t.Fatalf("host saw %s", gotInput)
	}
	if !strings.Contains(hooks.post, "from host") {
		t.Fatalf("PostToolUse saw %q", hooks.post)
	}
}

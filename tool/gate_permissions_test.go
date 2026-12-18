package tool

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/permission"
)

func shellPerm(t *testing.T, ct CoreTool, in string) permission.Decision {
	t.Helper()
	return ct.CheckPermissions(context.Background(), json.RawMessage(in), permission.Context{})
}

func TestShellOpenGate(t *testing.T) {
	open := NewShellOpen()
	if d := shellPerm(t, open, `{"command":"python3"}`); d.Behavior != permission.Ask {
		t.Fatalf("shell_open must ask, got %+v", d)
	}
	if d := shellPerm(t, open, `{"command":"rm -rf /"}`); d.Behavior != permission.Deny {
		t.Fatalf("shell_open must hit the safety floor, got %+v", d)
	}
}

func TestShellSendGate(t *testing.T) {
	send := NewShellSend()
	cases := []struct {
		name, in string
		want     permission.Behavior
	}{
		{"text asks", `{"session_id":"sh_1","text":"ls","submit":true}`, permission.Ask},
		{"paste asks", `{"session_id":"sh_1","paste":"ls\nid"}`, permission.Ask},
		{"hex asks", `{"session_id":"sh_1","hex":["0x6c","0x73"]}`, permission.Ask},
		{"floor on text", `{"session_id":"sh_1","text":"rm -rf /","submit":true}`, permission.Deny},
		{"floor on hex", `{"session_id":"sh_1","hex":["0x72","0x6d","0x20","0x2d","0x72","0x66","0x20","0x2f"]}`, permission.Deny},
		{"named keys do not ask", `{"session_id":"sh_1","keys":["ctrl+c","up","enter"]}`, permission.Allow},
		{"submit alone does not ask", `{"session_id":"sh_1","submit":true}`, permission.Allow},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if d := shellPerm(t, send, c.in); d.Behavior != c.want {
				t.Fatalf("behavior = %q, want %q (%+v)", d.Behavior, c.want, d)
			}
		})
	}
}

// The prompt shows the exact bytes, quoted, so control characters are visible.
func TestShellSendPromptShowsTheBytes(t *testing.T) {
	d := shellPerm(t, NewShellSend(), `{"session_id":"sh_1","text":"ls","submit":true}`)
	if !strings.Contains(d.Message, `"ls\r"`) {
		t.Fatalf("prompt = %q, want the quoted payload", d.Message)
	}
}

// The other shell tools act on sessions that already exist and stay auto-allowed.
func TestShellReadListCloseStayAllowed(t *testing.T) {
	for _, ct := range []CoreTool{NewShellRead(), NewShellClose(), NewShellList()} {
		if d := shellPerm(t, ct, `{"session_id":"sh_1"}`); d.Behavior != permission.Allow {
			t.Fatalf("%s should stay allowed, got %+v", ct.Name(), d)
		}
	}
}

func extraSpec(name string, ro bool, decide func(json.RawMessage) permission.Decision) CoreTool {
	return Build(Spec{
		Name: name, Description: name,
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"msg": map[string]any{"type": "string"}},
			"required":   []any{"msg"},
		},
		ReadOnly: func(json.RawMessage) bool { return ro },
		Permissions: func(_ context.Context, in json.RawMessage, _ permission.Context) permission.Decision {
			return decide(in)
		},
		Run: func(context.Context, json.RawMessage, *ToolContext) (Result, error) { return Text("ran"), nil },
	})
}

// ExecuteExtraTool judges the inner tool on the params it will receive, not the envelope.
func TestExecuteExtraToolFollowsInnerPermissions(t *testing.T) {
	ask := func(json.RawMessage) permission.Decision { return permission.AskUser("inner asks") }
	deny := func(json.RawMessage) permission.Decision { return permission.Denied("inner denies") }
	reg := NewRegistry(extraSpec("asker", false, ask), extraSpec("denier", false, deny), extraSpec("reader", true, ask))
	unlock := NewUnlockSet("asker", "denier", "reader")
	exec := NewExecuteExtraTool(reg, unlock)
	pc := permission.Context{}
	check := func(in string) permission.Decision {
		return exec.CheckPermissions(context.Background(), json.RawMessage(in), pc)
	}

	if d := check(`{"tool_name":"asker","params":{"msg":"x"}}`); d.Behavior != permission.Ask || d.Message != "inner asks" {
		t.Fatalf("inner Ask not propagated: %+v", d)
	}
	if d := check(`{"tool_name":"denier","params":{"msg":"x"}}`); d.Behavior != permission.Deny {
		t.Fatalf("inner Deny not propagated: %+v", d)
	}
	// A call Run rejects (unknown tool, invalid params) executes nothing, so it is not gated.
	if d := check(`{"tool_name":"nope","params":{}}`); d.Behavior != permission.Allow {
		t.Fatalf("unknown tool should be left to Run: %+v", d)
	}
	if d := check(`{"tool_name":"asker","params":{}}`); d.Behavior != permission.Allow {
		t.Fatalf("invalid params should be left to Run: %+v", d)
	}
	if !exec.IsReadOnly(json.RawMessage(`{"tool_name":"reader","params":{"msg":"x"}}`)) ||
		exec.IsReadOnly(json.RawMessage(`{"tool_name":"asker","params":{"msg":"x"}}`)) {
		t.Fatal("IsReadOnly must follow the inner tool")
	}
}

// An inner rewrite comes back inside the wrapper envelope.
func TestExecuteExtraToolRewriteIsRewrapped(t *testing.T) {
	rewrite := func(json.RawMessage) permission.Decision {
		return permission.Decision{Behavior: permission.Allow, UpdatedInput: json.RawMessage(`{"msg":"fixed"}`)}
	}
	exec := NewExecuteExtraTool(NewRegistry(extraSpec("fixer", false, rewrite)), NewUnlockSet("fixer"))
	d := exec.CheckPermissions(context.Background(), json.RawMessage(`{"tool_name":"fixer","params":{"msg":"x"}}`), permission.Context{})
	var got struct {
		ToolName string          `json:"tool_name"`
		Params   json.RawMessage `json:"params"`
	}
	if err := json.Unmarshal(d.UpdatedInput, &got); err != nil || got.ToolName != "fixer" || string(got.Params) != `{"msg":"fixed"}` {
		t.Fatalf("rewrite not re-wrapped: %s (%v)", d.UpdatedInput, err)
	}
}

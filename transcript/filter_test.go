package transcript

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

func TestMessageFilterMainAndSidechain(t *testing.T) {
	const sample = "private-sample"
	mask := strings.Repeat("x", len(sample))
	var redact func([]llm.ContentBlock)
	redact = func(blocks []llm.ContentBlock) {
		for i := range blocks {
			b := &blocks[i]
			b.Text = strings.ReplaceAll(b.Text, sample, mask)
			b.Thinking = strings.ReplaceAll(b.Thinking, sample, mask)
			// Deliberately rewrite the raw bytes in place to exercise ownership.
			if at := bytes.Index(b.Input, []byte(sample)); at >= 0 {
				copy(b.Input[at:], mask)
			}
			redact(b.Content)
		}
	}
	var identities [][2]string
	s := NewStoreWithMessageFilter(t.TempDir(), func(sessionID, agentID string, message *llm.Message) error {
		identities = append(identities, [2]string{sessionID, agentID})
		redact(message.Content)
		return nil
	})
	use := llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
		{Type: llm.BlockThinking, Thinking: sample},
		{Type: llm.BlockThinking, Thinking: "signed sample", Signature: "provider-signature"},
		{Type: llm.BlockRedactedThinking, Data: "opaque-provider-data"},
		{Type: llm.BlockToolUse, ID: "call1", Name: "sample", Input: json.RawMessage(`{"sample":"private-sample"}`)},
	}}
	result := llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{{
		Type: llm.BlockToolResult, ToolUseID: "call1", IsError: true,
		Content: []llm.ContentBlock{llm.TextBlock(sample)},
	}}}
	useBefore, err := json.Marshal(use)
	if err != nil {
		t.Fatal(err)
	}
	resultBefore, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	usage := llm.Usage{InputTokens: 13, OutputTokens: 7}
	meta := llm.BoundaryMeta{Trigger: "auto", PreTokens: 321, MessagesSummarized: 2}
	main := s.NewWriter("sess", "")
	main.RecordMessage(use, usage)
	main.RecordMessage(result, llm.Usage{})
	main.RecordBoundary(meta)
	main.RecordMessage(llm.BoundaryMessage(meta), llm.Usage{})
	side := s.NewWriter("sess", "sub")
	side.RecordMessage(use, usage)
	if err := main.Err(); err != nil {
		t.Fatal(err)
	}
	if err := side.Err(); err != nil {
		t.Fatal(err)
	}
	useAfter, _ := json.Marshal(use)
	resultAfter, _ := json.Marshal(result)
	if !bytes.Equal(useBefore, useAfter) || !bytes.Equal(resultBefore, resultAfter) {
		t.Fatal("filter changed the live conversation")
	}
	wantIdentities := [][2]string{{"sess", ""}, {"sess", ""}, {"sess", ""}, {"sess", "sub"}}
	if !reflect.DeepEqual(identities, wantIdentities) {
		t.Fatalf("filter identities = %v, want %v", identities, wantIdentities)
	}
	mainPath, sidePath := s.MainPath("sess"), s.AgentPath("sess", "sub")
	for _, path := range []string{mainPath, sidePath} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(data, []byte(sample)) || !bytes.Contains(data, []byte(mask)) {
			t.Fatal("persisted content was not filtered")
		}
	}
	recs, err := s.Load(mainPath)
	if err != nil || len(recs) != 4 {
		t.Fatalf("main records = %d, error = %v", len(recs), err)
	}
	last := ""
	for i, r := range recs {
		if r.SessionID != "sess" || r.AgentID != "" || r.IsSidechain || r.UUID == "" || r.Timestamp == "" || r.ParentUUID != last {
			t.Fatalf("main record %d identity or chain changed: %+v", i, r)
		}
		last = r.UUID
	}
	msgs, total := Messages(recs)
	if len(msgs) != 3 || total != usage || msgs[0].Role != llm.RoleAssistant || msgs[1].Role != llm.RoleUser {
		t.Fatalf("message order or usage changed: msgs=%d, usage=%+v", len(msgs), total)
	}
	if !sameContentShape(use.Content, msgs[0].Content) || !sameContentShape(result.Content, msgs[1].Content) {
		t.Fatal("tool identity or block structure changed")
	}
	if recs[2].Type != "boundary" || !reflect.DeepEqual(recs[2].Boundary, &meta) ||
		!reflect.DeepEqual(msgs[2], llm.BoundaryMessage(meta)) {
		t.Fatal("compaction boundary changed")
	}
	subs, err := s.Load(sidePath)
	if err != nil || len(subs) != 1 || !subs[0].IsSidechain || subs[0].SessionID != "sess" ||
		subs[0].AgentID != "sub" || subs[0].ParentUUID != "" || subs[0].UUID == "" ||
		subs[0].Usage == nil || *subs[0].Usage != usage || !reflect.DeepEqual(subs[0].Message, recs[0].Message) {
		t.Fatalf("sidechain record changed: records=%d, error=%v", len(subs), err)
	}
}

func TestMessageFilterRejectsStructuralChanges(t *testing.T) {
	message := func() llm.Message {
		return llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{{
			Type: llm.BlockToolResult, ToolUseID: "call1", Content: []llm.ContentBlock{llm.TextBlock("sample")},
		}}}
	}
	for _, tc := range []struct {
		name   string
		mutate func(*llm.Message)
	}{
		{"role", func(m *llm.Message) { m.Role = llm.RoleAssistant }},
		{"block count", func(m *llm.Message) { m.Content = nil }},
		{"block type", func(m *llm.Message) { m.Content[0].Type = llm.BlockText }},
		{"tool id", func(m *llm.Message) { m.Content[0].ID = "invented" }},
		{"tool name", func(m *llm.Message) { m.Content[0].Name = "invented" }},
		{"result id", func(m *llm.Message) { m.Content[0].ToolUseID = "other" }},
		{"error status", func(m *llm.Message) { m.Content[0].IsError = true }},
		{"nested count", func(m *llm.Message) { m.Content[0].Content = nil }},
		{"nested type", func(m *llm.Message) { m.Content[0].Content[0].Type = llm.BlockThinking }},
		{"signature", func(m *llm.Message) { m.Content[0].Content[0].Signature = "changed" }},
		{"invalid input", func(m *llm.Message) { m.Content[0].Input = json.RawMessage(`{`) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := NewStoreWithMessageFilter(t.TempDir(), func(_, _ string, msg *llm.Message) error {
				tc.mutate(msg)
				return nil
			})
			w := s.NewWriter("sess", "")
			w.RecordMessage(message(), llm.Usage{})
			if w.Err() == nil {
				t.Fatal("invalid projection did not fail closed")
			}
			if _, err := os.Stat(s.MainPath("sess")); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("invalid projection created a file: %v", err)
			}
		})
	}
}

func TestMessageFilterRejectsProtectedPayloadChanges(t *testing.T) {
	for _, tc := range []struct {
		name   string
		block  llm.ContentBlock
		mutate func(*llm.ContentBlock)
	}{
		{
			"signed thinking",
			llm.ContentBlock{Type: llm.BlockThinking, Thinking: "signed sample", Signature: "signature"},
			func(b *llm.ContentBlock) { b.Thinking = "changed" },
		},
		{
			"opaque thinking",
			llm.ContentBlock{Type: llm.BlockRedactedThinking, Data: "opaque data"},
			func(b *llm.ContentBlock) { b.Data = "changed" },
		},
		{
			"deleted tool input",
			llm.ContentBlock{Type: llm.BlockToolUse, ID: "call1", Name: "sample", Input: json.RawMessage(`{}`)},
			func(b *llm.ContentBlock) { b.Input = nil },
		},
		{
			"invented tool input",
			llm.ContentBlock{Type: llm.BlockToolUse, ID: "call1", Name: "sample"},
			func(b *llm.ContentBlock) { b.Input = json.RawMessage(`{}`) },
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := NewStoreWithMessageFilter(t.TempDir(), func(_, _ string, msg *llm.Message) error {
				tc.mutate(&msg.Content[0])
				return nil
			})
			w := s.NewWriter("sess", "")
			w.RecordMessage(llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{tc.block}}, llm.Usage{})
			if w.Err() == nil {
				t.Fatal("changed protected payload accepted")
			}
			if _, err := os.Stat(s.MainPath("sess")); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("invalid projection created a file: %v", err)
			}
		})
	}
}

func TestMessageFilterRejectsBoundaryMutation(t *testing.T) {
	s := NewStoreWithMessageFilter(t.TempDir(), func(_, _ string, message *llm.Message) error {
		message.Content[0].Input = json.RawMessage(`{"pre_tokens":1}`)
		return nil
	})
	w := s.NewWriter("sess", "")
	w.RecordMessage(llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto", PreTokens: 321}), llm.Usage{})
	if w.Err() == nil {
		t.Fatal("changed compaction metadata accepted")
	}
	if _, err := os.Stat(s.MainPath("sess")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("invalid projection created a file: %v", err)
	}
}

func TestMessageFilterErrorRejectsWholeBatch(t *testing.T) {
	filterErr := errors.New("projection rejected")
	s := NewStoreWithMessageFilter(t.TempDir(), func(_, _ string, message *llm.Message) error {
		if message.Text() == "reject" {
			return filterErr
		}
		message.Content[0].Text = "projected"
		return nil
	})
	w := s.NewWriter("sess", "")
	w.RecordMessage(llm.UserText("first"), llm.Usage{})
	path := s.MainPath("sess")
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	good, bad := llm.UserText("prior"), llm.UserText("reject")
	if err := s.Append(path, Record{Message: &good}, Record{Message: &bad}); !errors.Is(err, filterErr) {
		t.Fatalf("batch error = %v, want %v", err, filterErr)
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(before, after) || good.Text() != "prior" || bad.Text() != "reject" {
		t.Fatal("rejected batch changed the transcript or input messages")
	}
	w.RecordMessage(bad, llm.Usage{})
	w.RecordMessage(llm.UserText("last"), llm.Usage{})
	if !errors.Is(w.Err(), filterErr) {
		t.Fatalf("writer error = %v, want %v", w.Err(), filterErr)
	}
	recs, err := s.Load(path)
	if err != nil || len(recs) != 2 || recs[1].ParentUUID != recs[0].UUID || recs[1].Message.Text() != "projected" {
		t.Fatalf("failed projection broke the chain: records=%d, error=%v", len(recs), err)
	}
}

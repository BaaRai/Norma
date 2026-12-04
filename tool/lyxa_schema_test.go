package tool

import (
	"encoding/json"
	"testing"
)

// LYXA regression: required as []string, additionalProperties semantics.
func TestLYXASchemaContract(t *testing.T) {
	str := map[string]any{"type": "string"}
	nested := map[string]any{"type": "object", "properties": map[string]any{"host": str}, "required": []any{"host"}, "additionalProperties": false}
	base := func(ap any, req any) map[string]any {
		s := map[string]any{"type": "object", "properties": map[string]any{"q": str, "opt": str, "target": nested}}
		if req != nil {
			s["required"] = req
		}
		if ap != nil {
			s["additionalProperties"] = ap
		}
		return s
	}
	cases := []struct {
		name   string
		schema map[string]any
		in     string
		ok     bool
	}{
		{"declared props valid", base(false, []any{"q"}), `{"q":"a","opt":"b"}`, true},
		{"optional omitted", base(false, []any{"q"}), `{"q":"a"}`, true},
		{"missing required ([]any)", base(false, []any{"q"}), `{"opt":"b"}`, false},
		{"missing required ([]string)", base(false, []string{"q"}), `{}`, false},
		{"required []string satisfied", base(false, []string{"q"}), `{"q":"a"}`, true},
		{"unexpected prop, additionalProperties false", base(false, []any{"q"}), `{"q":"a","evil":1}`, false},
		{"unexpected prop, additionalProperties absent", base(nil, []any{"q"}), `{"q":"a","extra":1}`, true},
		{"unexpected prop, additionalProperties true", base(true, []any{"q"}), `{"q":"a","extra":1}`, true},
		{"additionalProperties schema ok", base(str, []any{"q"}), `{"q":"a","extra":"s"}`, true},
		{"additionalProperties schema violated", base(str, []any{"q"}), `{"q":"a","extra":7}`, false},
		{"nested valid", base(false, []any{"q"}), `{"q":"a","target":{"host":"h"}}`, true},
		{"nested missing required", base(false, []any{"q"}), `{"q":"a","target":{}}`, false},
		{"nested unexpected prop", base(false, []any{"q"}), `{"q":"a","target":{"host":"h","port":1}}`, false},
		{"truncated JSON", base(false, []any{"q"}), `{"q": `, false},
	}
	for _, c := range cases {
		err := ValidateInput(c.schema, json.RawMessage(c.in))
		if (err == nil) != c.ok {
			t.Errorf("%s: input %s -> err=%v, want ok=%v", c.name, c.in, err, c.ok)
		}
	}
}

package tool

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestSearXNGProvider(t *testing.T) {
	var gotQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"results":[{"url":"https://a.example/","title":"A","content":"desc A"},{"url":"https://b.example/","title":"B","content":"desc B"}]}`))
	}))
	defer srv.Close()

	prov, err := newSearchProvider(WebSearchConfig{Backend: "searxng", SearXNGBaseURL: srv.URL + "/", SearXNGCategories: "general", SearXNGLanguage: "en"})
	if err != nil {
		t.Fatal(err)
	}
	res, err := prov.Search(context.Background(), "test query", 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 2 || res[0].URL != "https://a.example/" || res[1].Title != "B" {
		t.Fatalf("bad results %+v", res)
	}
	for _, want := range []string{"q=test+query", "format=json", "categories=general", "language=en"} {
		if !strings.Contains(gotQuery, want) {
			t.Fatalf("query %q missing %q", gotQuery, want)
		}
	}
}

func TestSearXNGRequiresBaseURL(t *testing.T) {
	if _, err := newSearchProvider(WebSearchConfig{Backend: "searxng"}); err == nil {
		t.Fatal("expected error without base URL")
	}
}

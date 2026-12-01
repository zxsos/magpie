package gateway

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestVertexViewImageTurn(t *testing.T) {
	v := &vertexUp{}
	v.reply = vertexTurnsAway
	s := vertexServe(t, v, vertexLevels)
	const img = "data:image/png;base64,iVBORw0KGgo="
	hist := `{"type":"message","role":"user","content":[{"type":"input_text","text":"look at the screenshot"}]},` +
		`{"type":"function_call","name":"view_image","arguments":"{\"path\":\"/tmp/a.png\"}","call_id":"call_1"},`
	for name, tail := range map[string]string{
		"array":         `{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"ok"},{"type":"input_image","image_url":"` + img + `","detail":"high"}]}`,
		"imageonly":     `{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","image_url":"` + img + `"}]}`,
		"separate":      `{"type":"function_call_output","call_id":"call_1","output":"ok"},{"type":"message","role":"user","content":[{"type":"input_image","image_url":"` + img + `"}]}`,
		"separate-asst": `{"type":"function_call_output","call_id":"call_1","output":"ok"},{"type":"message","role":"assistant","content":[{"type":"input_image","image_url":"` + img + `"}]}`,
	} {
		rec := codexPostTo(s, `{"model":"google-vertex/gemini-3.8-flash","instructions":"You are Codex.","stream":true,"tools":[{"type":"function","name":"view_image","parameters":{"type":"object","properties":{}}}],"input":[`+hist+tail+`]}`)
		if rec.Code != http.StatusOK || strings.Contains(rec.Body.String(), "model turn") {
			t.Errorf("%s: %d %s", name, rec.Code, rec.Body.String())
			continue
		}
		b, _ := json.Marshal(v.last(t).body["contents"])
		if !strings.Contains(string(b), "iVBORw0KGgo=") {
			t.Errorf("%s: the image was lost: %s", name, b)
		}
		if role, _ := lastTurn(t, v.last(t).body["contents"]); role != "user" {
			t.Errorf("%s: ends with %s: %s", name, role, b)
		}
	}
}

// Parallel tool calls arriving as separate tool-result messages (as parseChat
// and parseResponses emit them) must keep every functionResponse together in
// one turn before emitting tool images or audio in the following user turn on
// Vertex AI (#6799).
func TestVertexParallelToolImagesKeepResponsesTogether(t *testing.T) {
	v := &vertexUp{}
	v.reply = func(n int, body map[string]any) (int, string) {
		if code, msg := vertexTurnsAway(n, body); code != http.StatusOK {
			return code, msg
		}
		raw, _ := json.Marshal(body)
		if !geminiAnswersEveryCall(raw) {
			return http.StatusBadRequest, `{"error":{"code":400,"message":"Please ensure that the number of function response parts is equal to the number of function call parts of the function call turn.","status":"INVALID_ARGUMENT"}}`
		}
		return http.StatusOK, vertexPong
	}
	s := vertexServe(t, v, vertexLevels)
	const imgURL = "data:image/png;base64,iVBORw0KGgo="
	rec := vertexPost(s, "/v1/chat/completions", `{"model":"google-vertex/gemini-3.8-flash","stream":true,`+
		`"tools":[`+
		`{"type":"function","function":{"name":"read_one","parameters":{"type":"object","properties":{}}}},`+
		`{"type":"function","function":{"name":"read_two","parameters":{"type":"object","properties":{}}}}],`+
		`"messages":[`+
		`{"role":"user","content":"run both"},`+
		`{"role":"assistant","content":null,"tool_calls":[`+
		`{"id":"c1","type":"function","function":{"name":"read_one","arguments":"{}"}},`+
		`{"id":"c2","type":"function","function":{"name":"read_two","arguments":"{}"}}]},`+
		`{"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"a.png"},{"type":"image_url","image_url":{"url":"`+imgURL+`"}}]},`+
		`{"role":"tool","tool_call_id":"c2","content":"ok"}]}`)
	if rec.Code != http.StatusOK || strings.Contains(rec.Body.String(), "function response parts") || strings.Contains(rec.Body.String(), "model turn") {
		t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
	}
	b, _ := json.Marshal(v.last(t).body["contents"])
	var got []struct {
		Role  string           `json:"role"`
		Parts []map[string]any `json:"parts"`
	}
	if err := json.Unmarshal(b, &got); err != nil || len(got) != 4 {
		t.Fatalf("want 4 turns, got %s", b)
	}
	if got[2].Role != "user" || len(got[2].Parts) != 2 || got[2].Parts[0]["functionResponse"] == nil || got[2].Parts[1]["functionResponse"] == nil {
		t.Fatalf("parallel functionResponse turn split or mixed: %s", b)
	}
	if got[3].Role != "user" || len(got[3].Parts) != 1 || got[3].Parts[0]["inlineData"] == nil {
		t.Fatalf("trailing image turn: %s", b)
	}

	const img1 = "QUFB"
	const img2 = "QkJC"
	const audio = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA="
	for _, tc := range []struct {
		name      string
		tail      []Message
		wantParts int
		wantText  string
	}{
		{
			name: "first-image",
			tail: []Message{
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c1", Text: "a.png", Images: []Part{{Kind: Image, MediaType: "image/png", Data: img1}}}}},
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c2", Text: "ok"}}},
			},
			wantParts: 1,
		},
		{
			name: "first-audio",
			tail: []Message{
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c1", Text: "recorded", Audio: []Part{{Kind: File, MediaType: "audio/wav", Data: audio}}}}},
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c2", Text: "ok"}}},
			},
			wantParts: 1,
		},
		{
			name: "both-images-and-user-text",
			tail: []Message{
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c1", Text: "a.png", Images: []Part{{Kind: Image, MediaType: "image/png", Data: img1}}}}},
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c2", Text: "b.png", Images: []Part{{Kind: Image, MediaType: "image/png", Data: img2}}}}},
				{Role: "user", Parts: []Part{{Kind: Text, Text: "which is bigger?"}}},
			},
			wantParts: 3,
			wantText:  "which is bigger?",
		},
	} {
		msgs := append([]Message{
			{Role: "user", Parts: []Part{{Kind: Text, Text: "run both"}}},
			{Role: "assistant", Parts: []Part{
				{Kind: ToolCall, ID: "c1", Name: "read_one", Args: json.RawMessage(`{}`)},
				{Kind: ToolCall, ID: "c2", Name: "read_two", Args: json.RawMessage(`{}`)},
			}},
		}, tc.tail...)
		raw, err := buildVertex(&Request{Messages: msgs}, "gemini-4-neon")
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		var q struct {
			Contents []struct {
				Role  string           `json:"role"`
				Parts []map[string]any `json:"parts"`
			} `json:"contents"`
		}
		if err := json.Unmarshal(raw, &q); err != nil {
			t.Fatalf("%s: unmarshal: %v", tc.name, err)
		}
		if len(q.Contents) != 4 {
			t.Errorf("%s: want 4 turns, got %d: %s", tc.name, len(q.Contents), raw)
			continue
		}
		respTurn, mediaTurn := q.Contents[2], q.Contents[3]
		if respTurn.Role != "user" || len(respTurn.Parts) != 2 ||
			respTurn.Parts[0]["functionResponse"] == nil || respTurn.Parts[1]["functionResponse"] == nil {
			t.Errorf("%s: parallel functionResponse turn split or mixed: %s", tc.name, raw)
		}
		if mediaTurn.Role != "user" || len(mediaTurn.Parts) != tc.wantParts {
			t.Errorf("%s: media turn want %d parts, got %s", tc.name, tc.wantParts, raw)
			continue
		}
		for i := 0; i < tc.wantParts; i++ {
			if tc.wantText != "" && i == tc.wantParts-1 {
				if mediaTurn.Parts[i]["text"] != tc.wantText {
					t.Errorf("%s: trailing text = %v, want %q", tc.name, mediaTurn.Parts[i], tc.wantText)
				}
				continue
			}
			if mediaTurn.Parts[i]["inlineData"] == nil {
				t.Errorf("%s: media part %d is not inlineData: %v", tc.name, i, mediaTurn.Parts[i])
			}
		}
	}
}

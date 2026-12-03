package gateway

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/yetone/magpie/internal/provider"
)

// AskProtocol is the API magpie's own ask of model ("<provider>/<model>")
// is put to the gateway in: memory's reading of conversations and its
// tidy, the translation of the Plugins page's and Library's listings
// (internal/gui completeAs), a routing group's review (review), and
// Claude Code's advisor (advise). It is the API the provider is asked the
// model on first (usable, and Claude on Messages where it is served, as
// attempt asks it), of Chat, Responses and Anthropic, so the ask is
// relayed as written, as an agent speaking that API is, and not
// translated from Anthropic's Messages: the translation adds what an
// agent's own request wouldn't carry (prompt_cache_key, ownCacheKey), and
// a vendor that turns that away answered every translation with 400
// while a client's own Chat request got 200 (Timzevk on X, Index-Translate
// on a provider added by its address; #8870). Anthropic for a routing
// group, whose members may speak different APIs, a model no provider has,
// or one served on Gemini alone, which is translated as before.
func (s *Server) AskProtocol(model string) provider.Protocol {
	if provider.IsGroupRef(model) {
		return provider.Anthropic
	}
	p, m, ok := provider.Resolve(model)
	if !ok {
		return provider.Anthropic
	}
	apis := s.usable(p, m)
	if p.OnMessages(m) && slices.Contains(apis, provider.Anthropic) {
		return provider.Anthropic
	}
	for _, proto := range apis {
		switch proto {
		case provider.Chat, provider.Responses, provider.Anthropic:
			return proto
		}
	}
	return provider.Anthropic
}

// consultOut holds the text, normalized stop reason, output token count,
// block kinds, and any API-level error from a consultation reply (review
// or advise).
type consultOut struct {
	text   string
	stop   string
	output int
	kinds  []string
	hasErr bool
	errMsg string
}

// consultBody builds the request body and local gateway URL for an
// internal consultation request (review or advise) in proto's API.
func consultBody(proto provider.Protocol, c *Request, model string) ([]byte, string) {
	switch proto {
	case provider.Chat:
		return buildChat(c, model, "", false), "http://magpie/v1/chat/completions"
	case provider.Responses:
		return buildResponses(c, model, "", false), "http://magpie/v1/responses"
	default:
		return buildAnthropic(c, model), "http://magpie/v1/messages"
	}
}

// parseConsultReply extracts the reply text, stop reason, output token
// count, block kinds, and error state from a response in proto's API.
func parseConsultReply(proto provider.Protocol, body []byte) (consultOut, error) {
	switch proto {
	case provider.Chat:
		var out struct {
			Choices []struct {
				Message struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
			Usage struct {
				Completion int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			return consultOut{}, fmt.Errorf("a reply that isn't a chat completion: %w", err)
		}
		res := consultOut{
			output: out.Usage.Completion,
			hasErr: out.Error != nil,
		}
		if out.Error != nil {
			res.errMsg = out.Error.Message
		}
		if len(out.Choices) > 0 {
			c := out.Choices[0]
			res.text = afterThought(c.Message.Content)
			switch c.FinishReason {
			case "length":
				res.stop = "max_tokens"
			case "stop":
				res.stop = "end_turn"
			case "tool_calls":
				res.stop = "tool_use"
			default:
				res.stop = c.FinishReason
			}
			if c.Message.ReasoningContent != "" || c.Message.Reasoning != "" {
				res.kinds = append(res.kinds, "thinking")
			}
			if c.Message.Content != "" {
				res.kinds = append(res.kinds, "text")
			}
		}
		return res, nil
	case provider.Responses:
		var out struct {
			Status            string `json:"status"`
			IncompleteDetails *struct {
				Reason string `json:"reason"`
			} `json:"incomplete_details"`
			Output []struct {
				Type    string `json:"type"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"output"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
			Usage struct {
				Output int `json:"output_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			return consultOut{}, fmt.Errorf("a reply that isn't a response: %w", err)
		}
		res := consultOut{
			output: out.Usage.Output,
			hasErr: out.Error != nil,
		}
		if out.Error != nil {
			res.errMsg = out.Error.Message
		}
		var b strings.Builder
		kinds := make([]string, 0, len(out.Output))
		for _, o := range out.Output {
			kinds = append(kinds, o.Type)
			if o.Type != "message" {
				continue
			}
			for _, c := range o.Content {
				if c.Type == "output_text" {
					b.WriteString(c.Text)
				}
			}
		}
		res.text = b.String()
		res.kinds = kinds
		if d := out.IncompleteDetails; d != nil && d.Reason == "max_output_tokens" {
			res.stop = "max_tokens"
		} else if out.Status == "completed" {
			res.stop = "end_turn"
		} else {
			res.stop = out.Status
		}
		return res, nil
	default:
		var out struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
			StopReason string `json:"stop_reason"`
			Usage      struct {
				Output int `json:"output_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			return consultOut{}, fmt.Errorf("a reply that isn't a message: %w", err)
		}
		res := consultOut{
			stop:   out.StopReason,
			output: out.Usage.Output,
			hasErr: out.Error != nil,
		}
		if out.Error != nil {
			res.errMsg = out.Error.Message
		}
		var b strings.Builder
		kinds := make([]string, 0, len(out.Content))
		for _, c := range out.Content {
			kinds = append(kinds, c.Type)
			if c.Type == "text" {
				b.WriteString(c.Text)
			}
		}
		res.text = b.String()
		res.kinds = kinds
		return res, nil
	}
}

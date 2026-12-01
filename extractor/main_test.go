package main

import (
	"strings"
	"testing"
	"time"
)

func TestFullQuery(t *testing.T) {
	cases := []struct {
		page       int
		wantOffset string
	}{
		{1, "0"},
		{3, "20000"},
		{10, "90000"},
	}
	for _, c := range cases {
		q := fullQuery(c.page)
		if got := q.Get("$offset"); got != c.wantOffset {
			t.Errorf("page %d: $offset = %s, want %s", c.page, got, c.wantOffset)
		}
		if got := q.Get("$limit"); got != "10000" {
			t.Errorf("page %d: $limit = %s, want 10000", c.page, got)
		}
		if got := q.Get("$order"); got != "crash_date DESC,crash_record_id" {
			t.Errorf("page %d: $order = %q", c.page, got)
		}
		if got := q.Get("$select"); got != ":*, *" {
			t.Errorf("page %d: $select = %q, want system fields included", c.page, got)
		}
		if q.Has("$where") {
			t.Errorf("page %d: full mode must not filter by :updated_at", c.page)
		}
	}
}

func TestIncrementalQuery(t *testing.T) {
	q := incrementalQuery("2026-12-01T16:54:58.647Z", 20000)

	want := map[string]string{
		"$select": ":*, *",
		"$where":  ":updated_at > '2026-12-01T16:54:58.647Z'",
		"$order":  ":updated_at, :id",
		"$limit":  "10000",
		"$offset": "20000",
	}
	for key, value := range want {
		if got := q.Get(key); got != value {
			t.Errorf("%s = %q, want %q", key, got, value)
		}
	}

	// The encoded query must survive URL encoding intact (':' '>' and quotes are escaped)
	encoded := q.Encode()
	if !strings.Contains(encoded, "%24where=%3Aupdated_at+%3E+%272026-12-01T16%3A54%3A58.647Z%27") {
		t.Errorf("unexpected encoding: %s", encoded)
	}
}

func TestLookbackStart(t *testing.T) {
	wmTime, from, err := lookbackStart("2026-12-01T17:04:58.647Z", 10*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	if from != "2026-12-01T16:54:58.647Z" {
		t.Errorf("from = %s, want 2026-12-01T16:54:58.647Z", from)
	}
	if want := time.Date(2026, 12, 1, 17, 4, 58, 647_000_000, time.UTC); !wmTime.Equal(want) {
		t.Errorf("watermark time = %s, want %s", wmTime, want)
	}

	// Lookback crossing midnight, and zero lookback
	if _, from, _ := lookbackStart("2026-12-02T00:05:00.000Z", 10*time.Minute); from != "2026-12-01T23:55:00.000Z" {
		t.Errorf("across midnight: from = %s", from)
	}
	if _, from, _ := lookbackStart("2026-12-01T17:04:58.647Z", 0); from != "2026-12-01T17:04:58.647Z" {
		t.Errorf("zero lookback: from = %s", from)
	}

	// A watermark with a non-UTC offset is normalised to UTC for the API
	if _, from, _ := lookbackStart("2026-12-01T11:00:00-06:00", time.Minute); from != "2026-12-01T16:59:00.000Z" {
		t.Errorf("offset watermark: from = %s", from)
	}

	if _, _, err := lookbackStart("not a timestamp", time.Minute); err == nil {
		t.Error("expected an error for an invalid watermark")
	}
}

func TestGetenv(t *testing.T) {
	t.Setenv("CRASH_TEST_SET", "http://rustfs:9000")
	if got := getenv("CRASH_TEST_SET", "http://localhost:9000"); got != "http://rustfs:9000" {
		t.Errorf("set variable: got %s", got)
	}

	t.Setenv("CRASH_TEST_EMPTY", "")
	if got := getenv("CRASH_TEST_EMPTY", "fallback"); got != "fallback" {
		t.Errorf("empty variable should use the fallback, got %q", got)
	}

	if got := getenv("CRASH_TEST_DEFINITELY_UNSET", "fallback"); got != "fallback" {
		t.Errorf("unset variable should use the fallback, got %q", got)
	}
}

func TestParseSince(t *testing.T) {
	cases := map[string]string{
		"2026-11-29":                "2026-11-29T00:00:00.000Z",
		"2026-11-29T15:04:05":       "2026-11-29T15:04:05.000Z",
		"2026-11-29T15:04:05Z":      "2026-11-29T15:04:05.000Z",
		"2026-11-29T09:04:05-06:00": "2026-11-29T15:04:05.000Z",
	}
	for in, want := range cases {
		got, err := parseSince(in)
		if err != nil || got != want {
			t.Errorf("parseSince(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	if _, err := parseSince("yesterday"); err == nil {
		t.Error("expected an error for an unparseable -since")
	}
}

func TestBronzeKey(t *testing.T) {
	run := time.Date(2026, 12, 1, 23, 15, 11, 0, time.UTC)
	if got := bronzeKey(run, "incremental", 1); got != "crashes/2026-12-01/231511_incremental_page01.json" {
		t.Errorf("got %s", got)
	}
}

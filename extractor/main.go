package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	awshttp "github.com/aws/aws-sdk-go-v2/aws/transport/http"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
	amqp "github.com/rabbitmq/amqp091-go"
)

const (
	baseURL      = "https://data.cityofchicago.org/resource/85ca-t3if.json"
	pageSize     = 10000
	totalPages   = 10 // full mode only
	queueName    = "bronze_files"
	maxRetries   = 5
	bronzeBucket = "bronze"
	// The watermark lives next to the data it describes, under a prefix the transformer never sees
	// (it only processes keys announced on the queue).
	watermarkKey = "_state/crashes_watermark.json"
)

var httpClient = &http.Client{Timeout: 5 * time.Minute}

// watermark records how far incremental loads have got.
//
// It stores the Socrata system field :updated_at (when a record last changed), not crash_date.
// Crash reports are amended after the fact (injuries added, causes corrected), which changes
// :updated_at but not crash_date. A crash_date watermark would never see those amendments, and
// late-filed reports for old crashes would be skipped. Asking for "everything changed since the
// last run" catches new crashes and amended ones alike.
type watermark struct {
	LastUpdatedAt string `json:"last_updated_at"`
}

// fetchOnce downloads one page for the given query and returns the raw body and parsed records.
func fetchOnce(query url.Values) ([]byte, []map[string]any, error) {
	req, err := http.NewRequest("GET", baseURL+"?"+query.Encode(), nil)
	if err != nil {
		return nil, nil, err
	}
	// Send the app token (if set) for higher rate limits
	if token := os.Getenv("SOCRATA_APP_TOKEN"); token != "" {
		req.Header.Set("X-App-Token", token)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, nil, fmt.Errorf("API returned status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, err
	}

	var records []map[string]any
	if err := json.Unmarshal(body, &records); err != nil {
		return nil, nil, err
	}
	return body, records, nil
}

// fetchPage retries fetchOnce, waiting longer after each failure.
func fetchPage(query url.Values, page int) ([]byte, []map[string]any, error) {
	var lastErr error
	for attempt := 1; attempt <= maxRetries; attempt++ {
		body, records, err := fetchOnce(query)
		if err == nil {
			return body, records, nil
		}
		lastErr = err
		if attempt < maxRetries {
			wait := time.Duration(attempt*30) * time.Second
			fmt.Printf("Page %d attempt %d failed (%v). Retrying in %s...\n", page, attempt, err, wait)
			time.Sleep(wait)
		}
	}
	return nil, nil, fmt.Errorf("gave up after %d attempts: %w", maxRetries, lastErr)
}

// getenv returns the value of an environment variable, or fallback if unset/empty.
func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// fullQuery builds the API query for one page of the full backfill (newest crashes first).
func fullQuery(page int) url.Values {
	return url.Values{
		"$select": {":*, *"}, // include :updated_at so Silver/Gold can tell versions apart
		"$order":  {"crash_date DESC,crash_record_id"},
		"$limit":  {fmt.Sprint(pageSize)},
		"$offset": {fmt.Sprint((page - 1) * pageSize)},
	}
}

// incrementalQuery builds the API query for one page of records updated after `from`.
// Sorting by :updated_at with :id as a tie-breaker gives a stable order for offset paging.
// The tie-breaker matters: the city updates records in batches that share one timestamp.
func incrementalQuery(from string, offset int) url.Values {
	return url.Values{
		"$select": {":*, *"},
		"$where":  {fmt.Sprintf(":updated_at > '%s'", from)},
		"$order":  {":updated_at, :id"},
		"$limit":  {fmt.Sprint(pageSize)},
		"$offset": {fmt.Sprint(offset)},
	}
}

// lookbackStart parses the watermark and returns it, plus the API lower bound
// (watermark minus lookback) formatted for the $where filter.
func lookbackStart(watermark string, lookback time.Duration) (time.Time, string, error) {
	wmTime, err := time.Parse(time.RFC3339Nano, watermark)
	if err != nil {
		return time.Time{}, "", fmt.Errorf("watermark %q is not a valid timestamp: %w", watermark, err)
	}
	return wmTime, wmTime.Add(-lookback).UTC().Format("2006-01-02T15:04:05.000Z"), nil
}

// bronzeKey names a raw page: crashes/<date>/<HHMMSS>_<mode>_pageNN.json
func bronzeKey(runTime time.Time, mode string, page int) string {
	return fmt.Sprintf("crashes/%s/%s_%s_page%02d.json",
		runTime.Format("2006-01-02"), runTime.Format("150405"), mode, page)
}

// pipeline holds the connections shared by both modes.
type pipeline struct {
	ctx     context.Context
	store   *s3.Client
	ch      *amqp.Channel
	runTime time.Time
	mode    string
}

// savePage stores one raw page in Bronze, then announces it on RabbitMQ for the transformer.
func (p *pipeline) savePage(page int, body []byte, count int) error {
	key := bronzeKey(p.runTime, p.mode, page)

	_, err := p.store.PutObject(p.ctx, &s3.PutObjectInput{
		Bucket:      aws.String(bronzeBucket),
		Key:         aws.String(key),
		Body:        bytes.NewReader(body),
		ContentType: aws.String("application/json"),
	})
	if err != nil {
		return fmt.Errorf("upload of page %d failed: %w", page, err)
	}

	msg, _ := json.Marshal(map[string]any{
		"bucket":       bronzeBucket,
		"key":          key,
		"record_count": count,
		"created_at":   time.Now().Format(time.RFC3339),
	})
	err = p.ch.PublishWithContext(p.ctx, "", queueName, false, false, amqp.Publishing{
		ContentType:  "application/json",
		DeliveryMode: amqp.Persistent,
		Body:         msg,
	})
	if err != nil {
		return fmt.Errorf("publish for page %d failed: %w", page, err)
	}

	fmt.Printf("Page %2d: %d records -> %s/%s\n", page, count, bronzeBucket, key)
	return nil
}

// runFull is the original backfill: the newest 10 x 10K crashes by crash_date.
func (p *pipeline) runFull(startPage int) error {
	total := 0
	for page := startPage; page <= totalPages; page++ {
		body, records, err := fetchPage(fullQuery(page), page)
		if err != nil {
			return fmt.Errorf("page %d failed: %w (re-run with -mode full -start %d)", page, err, page)
		}
		if len(records) == 0 {
			fmt.Println("No more records, stopping.")
			break
		}
		if err := p.savePage(page, body, len(records)); err != nil {
			return err
		}
		total += len(records)
		time.Sleep(1 * time.Second) // be polite to the city's API
	}
	fmt.Printf("\nDone. %d records in %s\n", total, time.Since(p.runTime).Round(time.Second))
	return nil
}

// bufferedPage is a fetched page waiting to be published.
type bufferedPage struct {
	page  int
	body  []byte
	count int
}

// runIncremental loads only records changed since the watermark, then advances it.
func (p *pipeline) runIncremental(since string, lookback time.Duration) error {
	wm, found, err := p.readWatermark()
	if err != nil {
		// A real error (network, permissions) must not silently fall back to -since
		return fmt.Errorf("could not read watermark: %w", err)
	}

	var from string       // lower bound sent to the API
	var wmTime time.Time  // records after this are genuinely new
	maxUpdated := since   // becomes the next watermark
	var maxTime time.Time // never lets the watermark move backwards
	if !found {
		from = since
		fmt.Printf("No watermark at s3://%s/%s yet, starting from -since %s\n", bronzeBucket, watermarkKey, since)
	} else {
		// Lookback: re-read a short window before the watermark. A record can become visible in
		// the API after a run has already moved past its :updated_at (for example, the end of a
		// large batch still being written while we read), and a strict "> watermark" filter would
		// skip it forever. Re-read rows are harmless: Gold keeps one row per crash_record_id, and
		// identical versions simply tie.
		wmTime, from, err = lookbackStart(wm.LastUpdatedAt, lookback)
		if err != nil {
			return err
		}
		maxUpdated, maxTime = wm.LastUpdatedAt, wmTime
		fmt.Printf("Watermark: %s. Reading records updated after %s (%s lookback)\n", wm.LastUpdatedAt, from, lookback)
	}

	// Pages that contain only overlap (nothing newer than the watermark) are held back, so a run
	// with no genuinely new records publishes nothing. Once a new record appears, everything
	// buffered is published with it.
	var pending []bufferedPage
	seenNew := !found
	total, newCount := 0, 0

	for page, offset := 1, 0; ; page, offset = page+1, offset+pageSize {
		// No -start here: the watermark only moves after a complete run, so a failed run is
		// simply retried from the same watermark.
		body, records, err := fetchPage(incrementalQuery(from, offset), page)
		if err != nil {
			return fmt.Errorf("page %d failed: %w (watermark not moved, safe to re-run)", page, err)
		}
		if len(records) > 0 {
			total += len(records)
			for _, r := range records {
				s, _ := r[":updated_at"].(string)
				t, err := time.Parse(time.RFC3339Nano, s)
				if err != nil {
					continue
				}
				if !found || t.After(wmTime) {
					newCount++
					seenNew = true
				}
				if t.After(maxTime) {
					maxTime, maxUpdated = t, s
				}
			}
			pending = append(pending, bufferedPage{page, body, len(records)})
			if seenNew {
				for _, bp := range pending {
					if err := p.savePage(bp.page, bp.body, bp.count); err != nil {
						return fmt.Errorf("%w (watermark not moved, safe to re-run)", err)
					}
				}
				pending = nil
			}
		}
		if len(records) < pageSize { // a short page is the last page
			break
		}
		time.Sleep(1 * time.Second) // be polite to the city's API
	}

	if newCount == 0 {
		fmt.Printf("No new or updated records since %s (re-read %d in the lookback window). "+
			"Nothing published, watermark unchanged.\n", maxUpdated, total)
		return nil
	}
	fmt.Printf("%d new or updated records, plus %d re-read from the lookback window\n", newCount, total-newCount)

	// Only now, with every page saved and announced, is it safe to move the watermark.
	// If anything above failed, the next run re-reads the same window; Gold's dedupe by
	// crash_record_id makes re-loading a record harmless.
	if err := p.writeWatermark(watermark{LastUpdatedAt: maxUpdated}); err != nil {
		return fmt.Errorf("pages published but watermark write failed (next run will re-load them): %w", err)
	}
	fmt.Printf("\nDone. %d records in %s. Watermark -> %s\n", total, time.Since(p.runTime).Round(time.Second), maxUpdated)
	return nil
}

// readWatermark returns found=false (and no error) only when the watermark object doesn't exist.
func (p *pipeline) readWatermark() (watermark, bool, error) {
	var wm watermark
	out, err := p.store.GetObject(p.ctx, &s3.GetObjectInput{
		Bucket: aws.String(bronzeBucket),
		Key:    aws.String(watermarkKey),
	})
	if err != nil {
		var noKey *types.NoSuchKey
		var respErr *awshttp.ResponseError
		if errors.As(err, &noKey) || (errors.As(err, &respErr) && respErr.HTTPStatusCode() == http.StatusNotFound) {
			return wm, false, nil
		}
		return wm, false, err
	}
	defer out.Body.Close()
	if err := json.NewDecoder(out.Body).Decode(&wm); err != nil {
		return wm, false, fmt.Errorf("watermark file is not valid JSON: %w", err)
	}
	if wm.LastUpdatedAt == "" {
		return wm, false, errors.New("watermark file has no last_updated_at")
	}
	return wm, true, nil
}

func (p *pipeline) writeWatermark(wm watermark) error {
	body, _ := json.Marshal(wm)
	_, err := p.store.PutObject(p.ctx, &s3.PutObjectInput{
		Bucket:      aws.String(bronzeBucket),
		Key:         aws.String(watermarkKey),
		Body:        bytes.NewReader(body),
		ContentType: aws.String("application/json"),
	})
	return err
}

// parseSince accepts a date or timestamp and normalises it to UTC for the API filter.
func parseSince(s string) (string, error) {
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05", "2006-01-02"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UTC().Format("2006-01-02T15:04:05.000Z"), nil
		}
	}
	return "", fmt.Errorf("invalid -since %q (use e.g. 2026-11-29 or 2026-11-29T15:04:05Z)", s)
}

func run() error {
	mode := flag.String("mode", "incremental", `"incremental" (records changed since the watermark) or "full" (newest 100K crashes)`)
	startPage := flag.Int("start", 1, "full mode: page number to start from")
	since := flag.String("since", time.Now().UTC().AddDate(0, 0, -7).Format("2006-01-02T15:04:05"),
		"incremental mode: start point used only when no watermark exists yet")
	lookback := flag.Duration("lookback", 10*time.Minute,
		"incremental mode: re-read this window before the watermark to catch late-visible records")
	flag.Parse()

	if *mode != "full" && *mode != "incremental" {
		return fmt.Errorf(`invalid -mode %q (use "full" or "incremental")`, *mode)
	}
	sinceTS, err := parseSince(*since)
	if err != nil {
		return err
	}

	if os.Getenv("SOCRATA_APP_TOKEN") == "" {
		fmt.Println("Warning: SOCRATA_APP_TOKEN not set, requests may be throttled.")
	}

	ctx := context.TODO()

	// Connect to RustFS once
	store := s3.New(s3.Options{
		BaseEndpoint:               aws.String(getenv("S3_ENDPOINT", "http://localhost:9000")),
		Region:                     "us-east-1",
		Credentials:                credentials.NewStaticCredentialsProvider("rustfsadmin", "rustfsadmin", ""),
		UsePathStyle:               true,
		RequestChecksumCalculation: aws.RequestChecksumCalculationWhenRequired,
		ResponseChecksumValidation: aws.ResponseChecksumValidationWhenRequired,
	})

	// Connect to RabbitMQ once
	conn, err := amqp.Dial(getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/"))
	if err != nil {
		return fmt.Errorf("could not connect to RabbitMQ: %w", err)
	}
	defer conn.Close()

	ch, err := conn.Channel()
	if err != nil {
		return fmt.Errorf("could not open channel: %w", err)
	}
	defer ch.Close()

	if _, err := ch.QueueDeclare(queueName, true, false, false, false, nil); err != nil {
		return fmt.Errorf("could not create queue: %w", err)
	}

	p := &pipeline{ctx: ctx, store: store, ch: ch, runTime: time.Now(), mode: *mode}
	fmt.Printf("Mode: %s\n", *mode)
	if *mode == "full" {
		return p.runFull(*startPage)
	}
	if *lookback < 0 {
		return fmt.Errorf("invalid -lookback %s (must not be negative)", *lookback)
	}
	return p.runIncremental(sinceTS, *lookback)
}

func main() {
	// Exit non-zero on failure so schedulers like Airflow mark the task as failed
	if err := run(); err != nil {
		fmt.Println("Error:", err)
		os.Exit(1)
	}
}

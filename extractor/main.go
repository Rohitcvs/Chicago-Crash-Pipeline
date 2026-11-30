package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	amqp "github.com/rabbitmq/amqp091-go"
)

const (
	baseURL    = "https://data.cityofchicago.org/resource/85ca-t3if.json"
	pageSize   = 10000
	totalPages = 10
	queueName  = "bronze_files"
	maxRetries = 5
)

var httpClient = &http.Client{Timeout: 5 * time.Minute}

// fetchOnce downloads one page of crashes, newest first.
func fetchOnce(offset int) ([]byte, int, error) {
	url := fmt.Sprintf("%s?$limit=%d&$offset=%d&$order=crash_date%%20DESC,crash_record_id",
		baseURL, pageSize, offset)

	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, 0, err
	}
	// Send the app token (if set) for higher rate limits
	if token := os.Getenv("SOCRATA_APP_TOKEN"); token != "" {
		req.Header.Set("X-App-Token", token)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, 0, fmt.Errorf("API returned status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, err
	}

	var records []map[string]any
	if err := json.Unmarshal(body, &records); err != nil {
		return nil, 0, err
	}
	return body, len(records), nil
}

// fetchPage retries fetchOnce, waiting longer after each failure.
func fetchPage(offset, page int) ([]byte, int, error) {
	var lastErr error
	for attempt := 1; attempt <= maxRetries; attempt++ {
		body, count, err := fetchOnce(offset)
		if err == nil {
			return body, count, nil
		}
		lastErr = err
		if attempt < maxRetries {
			wait := time.Duration(attempt*30) * time.Second
			fmt.Printf("Page %d attempt %d failed (%v). Retrying in %s...\n", page, attempt, err, wait)
			time.Sleep(wait)
		}
	}
	return nil, 0, fmt.Errorf("gave up after %d attempts: %w", maxRetries, lastErr)
}

// getenv returns the value of an environment variable, or fallback if unset/empty.
func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func main() {
	startPage := flag.Int("start", 1, "page number to start from")
	flag.Parse()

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
		fmt.Println("Could not connect to RabbitMQ:", err)
		return
	}
	defer conn.Close()

	ch, err := conn.Channel()
	if err != nil {
		fmt.Println("Could not open channel:", err)
		return
	}
	defer ch.Close()

	if _, err := ch.QueueDeclare(queueName, true, false, false, false, nil); err != nil {
		fmt.Println("Could not create queue:", err)
		return
	}

	runTime := time.Now()
	totalFetched := 0

	for page := *startPage; page <= totalPages; page++ {
		offset := (page - 1) * pageSize

		// 1. Fetch one page (with retries)
		body, count, err := fetchPage(offset, page)
		if err != nil {
			fmt.Printf("Page %d failed: %v\n", page, err)
			fmt.Printf("Re-run with: go run main.go -start %d\n", page)
			return
		}
		if count == 0 {
			fmt.Println("No more records, stopping.")
			break
		}

		// 2. Save it to bronze
		key := fmt.Sprintf("crashes/%s/raw_%s_page%02d.json",
			runTime.Format("2006-01-02"), runTime.Format("150405"), page)

		_, err = store.PutObject(ctx, &s3.PutObjectInput{
			Bucket:      aws.String("bronze"),
			Key:         aws.String(key),
			Body:        bytes.NewReader(body),
			ContentType: aws.String("application/json"),
		})
		if err != nil {
			fmt.Printf("Upload of page %d failed: %v\n", page, err)
			return
		}

		// 3. Announce it on RabbitMQ
		msg, _ := json.Marshal(map[string]any{
			"bucket":       "bronze",
			"key":          key,
			"record_count": count,
			"created_at":   time.Now().Format(time.RFC3339),
		})
		err = ch.PublishWithContext(ctx, "", queueName, false, false, amqp.Publishing{
			ContentType:  "application/json",
			DeliveryMode: amqp.Persistent,
			Body:         msg,
		})
		if err != nil {
			fmt.Printf("Publish for page %d failed: %v\n", page, err)
			return
		}

		totalFetched += count
		fmt.Printf("Page %2d: %d records -> bronze/%s\n", page, count, key)

		time.Sleep(1 * time.Second) // be polite to the city's API
	}

	fmt.Printf("\nDone. %d records in %s\n", totalFetched, time.Since(runTime).Round(time.Second))
}

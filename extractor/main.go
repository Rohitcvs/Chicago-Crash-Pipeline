package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	amqp "github.com/rabbitmq/amqp091-go"
)

const apiURL = "https://data.cityofchicago.org/resource/85ca-t3if.json?$limit=1000&$order=crash_date%20DESC"

func main() {
	// 1. Fetch raw data from the Chicago API
	resp, err := http.Get(apiURL)
	if err != nil {
		fmt.Println("Request failed:", err)
		return
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		fmt.Println("Could not read response:", err)
		return
	}

	var records []map[string]any
	if err := json.Unmarshal(body, &records); err != nil {
		fmt.Println("Response was not valid JSON:", err)
		return
	}
	fmt.Printf("Fetched %d records\n", len(records))

	// 2. Connect to RustFS (S3-compatible storage)
	client := s3.New(s3.Options{
		BaseEndpoint:               aws.String("http://localhost:9000"),
		Region:                     "us-east-1",
		Credentials:                credentials.NewStaticCredentialsProvider("rustfsadmin", "rustfsadmin", ""),
		UsePathStyle:               true,
		RequestChecksumCalculation: aws.RequestChecksumCalculationWhenRequired,
		ResponseChecksumValidation: aws.ResponseChecksumValidationWhenRequired,
	})

	// 3. Save the raw JSON to the bronze bucket, organized by date
	now := time.Now()
	key := fmt.Sprintf("crashes/%s/raw_%s.json", now.Format("2006-01-02"), now.Format("150405"))

	_, err = client.PutObject(context.TODO(), &s3.PutObjectInput{
		Bucket:      aws.String("bronze"),
		Key:         aws.String(key),
		Body:        bytes.NewReader(body),
		ContentType: aws.String("application/json"),
	})
	if err != nil {
		fmt.Println("Upload failed:", err)
		return
	}
	fmt.Printf("Saved to bronze/%s\n", key)

	// 4. Connect to RabbitMQ and make sure the queue exists
	conn, err := amqp.Dial("amqp://guest:guest@localhost:5672/")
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

	queue, err := ch.QueueDeclare(
		"bronze_files", // queue name
		true,           // durable: survives a RabbitMQ restart
		false,          // don't auto-delete
		false,          // not exclusive
		false,          // wait for confirmation
		nil,
	)
	if err != nil {
		fmt.Println("Could not create queue:", err)
		return
	}

	// 5. Publish a message describing the new file
	msg, _ := json.Marshal(map[string]any{
		"bucket":       "bronze",
		"key":          key,
		"record_count": len(records),
		"created_at":   now.Format(time.RFC3339),
	})

	err = ch.PublishWithContext(context.TODO(), "", queue.Name, false, false, amqp.Publishing{
		ContentType:  "application/json",
		DeliveryMode: amqp.Persistent,
		Body:         msg,
	})
	if err != nil {
		fmt.Println("Could not publish message:", err)
		return
	}
	fmt.Println("Published message to queue:", queue.Name)
}

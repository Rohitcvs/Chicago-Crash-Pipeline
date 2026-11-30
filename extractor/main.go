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
}

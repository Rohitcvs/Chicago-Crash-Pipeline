package main

import (
	"encoding/json"
	"fmt"
	"net/http"
)

func main() {
	url := "https://data.cityofchicago.org/resource/85ca-t3if.json?$limit=5"

	resp, err := http.Get(url)
	if err != nil {
		fmt.Println("Request failed:", err)
		return
	}
	defer resp.Body.Close()

	var records []map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&records); err != nil {
		fmt.Println("Could not read JSON:", err)
		return
	}

	fmt.Printf("Got %d records\n\n", len(records))
	for _, r := range records {
		fmt.Println("ID:   ", r["crash_record_id"])
		fmt.Println("Date: ", r["crash_date"])
		fmt.Println("Cause:", r["prim_contributory_cause"])
		fmt.Println("---")
	}
}
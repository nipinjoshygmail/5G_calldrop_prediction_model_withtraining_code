import requests

url = "http://127.0.0.1:8000/predict"

payload = {
    "data": {
        "Signal Strength (dBm)": -105,
        "Download Speed (Mbps)": 12.5,
        "Upload Speed (Mbps)": 3.2,
        "Latency (ms)": 45,
        "Jitter (ms)": 12,
        "Battery Level (%)": 85,
        "Temperature (°C)": 42,
        "Connected Duration (min)": 15,
        "Handover Count": 4,
        "Data Usage (MB)": 500,
        "Ping to Google (ms)": 55,
        "VoNR_Enabled_Int": 1,
        "Location": "Highway_Zone_1",
        "Network Type": "5G NSA",
        "Device Model": "Samsung S21",
        "Carrier": "Carrier_A",
        "Band": "n78",
        "Network Congestion Level": "High"
    }
}

response = requests.post(url, json=payload)
print(response.json())
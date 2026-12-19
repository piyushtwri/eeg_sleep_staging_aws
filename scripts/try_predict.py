import mne
import requests
import os

raw= mne.io.read_raw_edf("data/raw/sleep-cassette/SC4001E0-PSG.edf", include=["EEG Fpz-Cz"], verbose="ERROR" )
signal= raw.get_data()[0]*1e6
start= int (10*3600* raw.info["sfreq"])
chunk= signal[start:start+20*3000]

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
response = requests.post(f"{API_URL}/predict",  json={"signal":chunk.tolist(), "sfreq":raw.info["sfreq"]})
print(response.status_code, response.json())
# ScamShield 🛡️
**AI Fraud Detection Assistant**

ScamShield is a multilingual scam detection web app that helps users identify suspicious emails, SMS messages, WhatsApp messages, websites, and job offers.

It gives:
- Scam probability
- Red flags
- Safe actions
- Translation support
- Image upload preview
- Login / signup UI
- Location input
- History dashboard

---

## 🚀 Features

- **Multilingual support** — English and Hindi
- **Scam probability score**
- **Red flag detection**
- **Safe action suggestions**
- **Text translation to English**
- **Image / screenshot upload**
- **Login and signup UI**
- **Location field**
- **History of checks**
- **Simple and user-friendly interface**

---

## 🛠️ Tech Stack

- **Frontend/UI:** Streamlit
- **Data handling:** Pandas, NumPy
- **Scam logic:** Python regex-based detection
- **Translation:** deep-translator
- **Language detection:** langdetect
- **Charts:** Plotly
- **Image handling:** Pillow

---

## 📦 Installation

Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn joblib requests beautifulsoup4 lxml langdetect deep-translator plotly streamlit-option-menu bcrypt pyjwt python-dotenv pillow
```

---

## ▶️ How to Run

After installing dependencies, run:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```bash
ScamShield/
├── app.py
├── requirements.txt
├── README.md
├── .env
├── data/
├── models/
├── utils/
└── pages/
```

---

## 💡 How It Works

1. User pastes a message, URL, or job offer.
2. ScamShield scans the content for suspicious patterns.
3. The app calculates a scam probability.
4. It shows red flags and safe actions.
5. Optional translation helps with Hindi/English input.
6. Users can upload screenshots for preview.

---

## 🧠 Example

### Input:
> Congratulations! You won ₹10 lakh. Click the link and share OTP now.

### Output:
- Scam Probability: 98%
- Red Flags:
  - Urgent language
  - Fake reward
  - OTP request
- Safe Actions:
  - Do not click unknown links
  - Do not share OTP or passwords
  - Verify sender using official sources

---

## 📌 Future Improvements

- Real AI scam detection model
- Secure login with database
- Website reputation checking
- OCR for image analysis
- More language support
- WhatsApp / SMS API integration
- Dark mode and improved analytics

---

## ⚠️ Disclaimer

ScamShield is a helpful safety tool, but it should not be treated as a final authority. Always verify suspicious messages manually before taking action.

---

## 👨‍💻 Author

Made with ❤️ for scam awareness and digital safety.

---

## 📄 License

This project is free to use for learning and personal development. Add a license file if you want to publish it publicly.

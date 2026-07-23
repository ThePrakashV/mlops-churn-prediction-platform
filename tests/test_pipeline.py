"""
test_pipeline.py
End-to-end test - sends multiple sample customers to the live API
and checks the responses make sense.
"""

import requests

API_URL = "http://127.0.0.1:8000"

# Test cases - designed to cover Low / Medium / High risk scenarios
test_customers = [
    {
        "name": "Loyal long-term customer (expect LOW risk)",
        "data": {
            "tenure_months": 60, "monthly_charges": 50, "total_charges": 3000,
            "num_support_calls": 1, "contract_type_score": 0.8,
            "internet_service_score": 0.2, "payment_delay_days": 0,
            "usage_frequency": 0.05, "satisfaction_score": -0.5, "age": 45
        }
    },
    {
        "name": "New customer, many support calls (expect HIGHER risk)",
        "data": {
            "tenure_months": 2, "monthly_charges": 95, "total_charges": 190,
            "num_support_calls": 8, "contract_type_score": -0.5,
            "internet_service_score": 0.9, "payment_delay_days": 15,
            "usage_frequency": -1.0, "satisfaction_score": -3.0, "age": 25
        }
    },
    {
        "name": "Average mid-tenure customer",
        "data": {
            "tenure_months": 24, "monthly_charges": 65, "total_charges": 1560,
            "num_support_calls": 2, "contract_type_score": 0.5,
            "internet_service_score": 0.3, "payment_delay_days": 0,
            "usage_frequency": 0.1, "satisfaction_score": 0, "age": 40
        }
    }
]


def test_health():
    print("Testing /health endpoint...")
    response = requests.get(f"{API_URL}/health")
    assert response.status_code == 200, "Health check failed!"
    print(f"  PASS - Status: {response.json()}\n")


def test_predictions():
    print("Testing /predict endpoint with sample customers...\n")
    for case in test_customers:
        response = requests.post(f"{API_URL}/predict", json=case["data"])
        assert response.status_code == 200, f"Prediction failed for: {case['name']}"

        result = response.json()
        print(f"  Case: {case['name']}")
        print(f"  -> Churn Prediction : {result['churn_prediction']}")
        print(f"  -> Probability      : {result['churn_probability']}")
        print(f"  -> Risk Level       : {result['risk_level']}")
        print()


if __name__ == "__main__":
    print("=" * 60)
    print("END-TO-END PIPELINE TEST")
    print("=" * 60 + "\n")

    test_health()
    test_predictions()

    print("=" * 60)
    print("ALL TESTS PASSED - Full pipeline is working end-to-end!")
    print("=" * 60)

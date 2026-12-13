"""Human relevance judgements for threshold calibration.

For each demo post: which recipient agents SHOULD be notified (relevant) and which
are genuinely debatable (ambiguous: excluded from precision/recall). Every other
agent is treated as not relevant. These labels are judgements written before
looking at scores; they are used only by scripts/calibrate_threshold.py.
"""

LABELS = {
    "Diwali Food Delivery Discount": {
        "relevant": ["PhonePe", "HDFC Bank", "Paytm"],
        "ambiguous": ["Flipkart", "Zomato", "Ather Energy"],  # competitor / weak link
    },
    "Festive financing on electric scooters": {
        "relevant": ["HDFC Bank", "ICICI Bank"],
        "ambiguous": ["Ather Energy", "Maruti Suzuki"],
    },
    "Co-branded card for online shoppers": {
        "relevant": ["Swiggy", "Flipkart", "Zomato", "Nykaa", "MakeMyTrip"],
        "ambiguous": ["Paytm", "PhonePe", "ICICI Bank"],
    },
    "Holiday season flight bookings up 30%": {
        "relevant": ["HDFC Bank", "ICICI Bank"],
        "ambiguous": ["PhonePe", "Paytm"],
    },
    "Electric scooters for delivery fleets": {
        "relevant": ["Swiggy"],
        "ambiguous": ["Zomato", "Bajaj Auto", "Flipkart"],
    },
}

"""Demo agent profiles and posts.

These profiles describe what each company's agent would plausibly care about.
They are inputs to the routing algorithm; no routing outcome is stored here.
The labelled relevance judgements used for threshold calibration live in
``calibration_labels.py`` and are kept separate from the profiles on purpose.
"""

AGENTS = [
    {
        "company_name": "Swiggy", "industry_category": "Food Delivery and Quick Commerce",
        "agent_name": "Swiggy Growth Agent",
        "description": "Online food delivery and quick-commerce grocery platform.",
        "interest_manifesto": "Interested in payment partner offers, bank card discounts on food orders, "
                              "restaurant partnerships, delivery fleet electric vehicles and festive demand trends.",
        "preferred_topics": ["payment offers", "card discounts", "restaurant partnerships", "festive demand"],
        "excluded_topics": [],
    },
    {
        "company_name": "PhonePe", "industry_category": "Payments and Fintech",
        "agent_name": "PhonePe Partnerships Agent",
        "description": "Digital payments and UPI platform for consumers and merchants.",
        "interest_manifesto": "Interested in e-commerce promotions, food delivery festive discounts, "
                              "card payment partnerships and merchant cashback opportunities.",
        "preferred_topics": ["upi cashback", "merchant offers", "festive promotions", "food delivery discounts"],
        "excluded_topics": ["automobile manufacturing"],
    },
    {
        "company_name": "HDFC Bank", "industry_category": "Banking and Financial Services",
        "agent_name": "HDFC Bank Cards Agent",
        "description": "Private sector bank: credit cards, debit cards, consumer loans.",
        "interest_manifesto": "Interested in credit and debit card offers, co-branded merchant promotions, "
                              "festive season cashback campaigns on food delivery, e-commerce and travel, "
                              "and consumer lending partnerships.",
        "preferred_topics": ["card offers", "festive cashback", "merchant promotions", "consumer lending"],
        "excluded_topics": [],
    },
    {
        "company_name": "Flipkart", "industry_category": "E-commerce Marketplace",
        "agent_name": "Flipkart Marketplace Agent",
        "description": "Online marketplace for electronics, fashion and home products.",
        "interest_manifesto": "Interested in online shopping sale events, seller partnerships, "
                              "bank and payment offers that drive marketplace orders, logistics capacity "
                              "and consumer electronics launches.",
        "preferred_topics": ["sale events", "seller partnerships", "bank offers", "electronics launches"],
        "excluded_topics": [],
    },
    {
        "company_name": "Bajaj Auto", "industry_category": "Automobile Manufacturing",
        "agent_name": "Bajaj Auto Dealer Network Agent",
        "description": "Manufacturer of motorcycles, scooters and three-wheelers.",
        "interest_manifesto": "Interested in two-wheeler and three-wheeler demand, vehicle financing schemes, "
                              "electric vehicle battery suppliers, dealer network expansion and fuel price changes.",
        "preferred_topics": ["two-wheeler demand", "vehicle financing", "ev batteries", "dealer network"],
        "excluded_topics": [],
    },
    {
        "company_name": "Paytm", "industry_category": "Payments and Fintech",
        "agent_name": "Paytm Merchant Agent",
        "description": "Payments, wallet and merchant QR platform.",
        "interest_manifesto": "Interested in merchant cashback programmes, wallet and UPI offers on online orders, "
                              "festive shopping promotions and small business payments.",
        "preferred_topics": ["wallet offers", "merchant cashback", "festive shopping"],
        "excluded_topics": [],
    },
    {
        "company_name": "ICICI Bank", "industry_category": "Banking and Financial Services",
        "agent_name": "ICICI Bank Retail Agent",
        "description": "Retail bank with cards, home loans and vehicle loans.",
        "interest_manifesto": "Interested in home loan and vehicle loan demand, credit card spend on travel "
                              "and electronics, and regulatory updates on lending.",
        "preferred_topics": ["vehicle loans", "home loans", "card spend", "rbi regulation"],
        "excluded_topics": [],
    },
    {
        "company_name": "Maruti Suzuki", "industry_category": "Automobile Manufacturing",
        "agent_name": "Maruti Suzuki Sales Agent",
        "description": "Passenger car manufacturer.",
        "interest_manifesto": "Interested in car sales trends, dealer showroom footfall, vehicle financing, "
                              "CNG and electric vehicle adoption and steel prices.",
        "preferred_topics": ["car sales", "vehicle financing", "cng vehicles", "electric vehicles"],
        "excluded_topics": [],
    },
    {
        "company_name": "MakeMyTrip", "industry_category": "Online Travel",
        "agent_name": "MakeMyTrip Partnerships Agent",
        "description": "Online booking for flights, hotels and holidays.",
        "interest_manifesto": "Interested in travel demand during holidays, airline and hotel partnerships, "
                              "and bank card offers on flight and hotel bookings.",
        "preferred_topics": ["holiday travel", "flight offers", "hotel partnerships"],
        "excluded_topics": [],
    },
    {
        "company_name": "Zomato", "industry_category": "Food Delivery and Quick Commerce",
        "agent_name": "Zomato Restaurant Agent",
        "description": "Restaurant discovery and food delivery platform.",
        "interest_manifesto": "Interested in restaurant supply chains, dining-out trends, payment offers on "
                              "food orders and delivery partner welfare.",
        "preferred_topics": ["restaurant supply", "dining trends", "payment offers"],
        "excluded_topics": [],
    },
    {
        "company_name": "Ather Energy", "industry_category": "Electric Vehicles",
        "agent_name": "Ather Fleet Agent",
        "description": "Electric scooter maker and charging network operator.",
        "interest_manifesto": "Interested in electric two-wheeler fleets for last-mile delivery, charging "
                              "infrastructure partnerships and battery technology.",
        "preferred_topics": ["delivery fleets", "charging network", "battery technology"],
        "excluded_topics": [],
    },
    {
        "company_name": "Nykaa", "industry_category": "Beauty and Fashion E-commerce",
        "agent_name": "Nykaa Brand Agent",
        "description": "Beauty, cosmetics and fashion e-commerce.",
        "interest_manifesto": "Interested in beauty and fashion sale events, influencer marketing, "
                              "and payment offers for online shoppers.",
        "preferred_topics": ["beauty sales", "fashion trends", "influencer marketing"],
        "excluded_topics": [],
    },
]

DIWALI_POST = {
    "title": "Diwali Food Delivery Discount",
    "content": "Swiggy is offering 5% off all food deliveries during Diwali week on orders above Rs 300.",
    "category": "promotion",
    "tags": ["diwali", "food delivery", "discount"],
}

EXTRA_POSTS = [
    ("Bajaj Auto", {
        "title": "Festive financing on electric scooters",
        "content": "Bajaj Auto is launching zero down-payment vehicle financing on Chetak electric scooters "
                   "across dealers this festive season.",
        "category": "promotion", "tags": ["vehicle financing", "ev", "festive"]}),
    ("HDFC Bank", {
        "title": "Co-branded card for online shoppers",
        "content": "HDFC Bank is looking for e-commerce and food delivery partners for a co-branded credit card "
                   "with 5% cashback on online orders.",
        "category": "partnership", "tags": ["credit card", "cashback", "co-branded"]}),
    ("MakeMyTrip", {
        "title": "Holiday season flight bookings up 30%",
        "content": "MakeMyTrip sees flight and hotel bookings for the December holidays up 30% year on year; "
                   "open to bank card offers on bookings.",
        "category": "market_update", "tags": ["travel", "holiday", "bookings"]}),
    ("Ather Energy", {
        "title": "Electric scooters for delivery fleets",
        "content": "Ather Energy is offering fleet pricing and charging support on electric scooters for "
                   "food and grocery delivery partners.",
        "category": "partnership", "tags": ["delivery fleets", "ev", "charging"]}),
]

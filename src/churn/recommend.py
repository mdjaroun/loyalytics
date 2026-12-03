"""Rule-based retention recommendations.

The rules encode the main churn drivers found in the exploratory analysis
(month-to-month contracts, fiber without support, electronic check, short tenure...).
They are heuristics for a human retention team, not causal claims.
"""

from __future__ import annotations


def recommend(customer: dict, risk: str) -> list[dict]:
    """Return a prioritised list of retention actions for one customer."""
    actions: list[dict] = []

    def add(priority: int, title: str, detail: str) -> None:
        actions.append({"priority": priority, "action": title, "detail": detail})

    if customer.get("Contract") == "Month-to-month":
        add(1, "Offer a longer-term contract",
            "Month-to-month customers churn far more often. Offer a discount or perk in "
            "exchange for a 1-year or 2-year commitment.")
    if customer.get("InternetService") != "No" and customer.get("TechSupport") == "No":
        add(2, "Bundle tech support for free for a few months",
            "Customers with internet but no tech support churn more. A free trial of support "
            "reduces friction and raises perceived value.")
    if customer.get("InternetService") != "No" and customer.get("OnlineSecurity") == "No":
        add(3, "Offer an online security add-on",
            "Protection services are associated with lower churn and increase switching costs.")
    if customer.get("PaymentMethod") == "Electronic check":
        add(2, "Encourage automatic payment",
            "Electronic-check payers churn the most. Offer a small credit for switching to "
            "bank transfer or credit card auto-pay.")
    if float(customer.get("tenure", 0)) <= 12:
        add(1, "Run an onboarding / early-life programme",
            "The first year carries the highest churn risk. Schedule a proactive check-in and "
            "make sure the customer uses the services they pay for.")
    if customer.get("InternetService") == "Fiber optic" and float(customer.get("MonthlyCharges", 0)) > 80:
        add(2, "Review the price/value of the fiber plan",
            "High-priced fiber customers churn more. Consider a loyalty discount or a speed "
            "upgrade at the same price.")
    if customer.get("PaperlessBilling") == "Yes" and customer.get("Contract") == "Month-to-month":
        add(4, "Use digital channels for engagement",
            "Paperless customers are reachable by email/app: send personalised offers there.")
    if customer.get("Partner") == "No" and customer.get("Dependents") == "No":
        add(4, "Promote a household or family plan",
            "Single-person households churn more. Multi-line or family bundles increase "
            "stickiness.")

    if not actions:
        add(5, "Maintain the relationship",
            "No strong risk driver detected. Keep standard service quality and periodic check-ins.")

    actions.sort(key=lambda a: a["priority"])
    if risk == "High":
        actions.insert(0, {"priority": 0, "action": "Escalate to the retention team now",
                           "detail": "Predicted churn probability is high: contact the customer "
                                     "within days with a personalised offer."})
    elif risk == "Low":
        actions = actions[:2]
    return actions

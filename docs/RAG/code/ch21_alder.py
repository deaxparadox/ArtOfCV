"""Shared Chapter 21 corpus: short operations notes whose facts link up."""

NOTES = {
    "n01": "Order 1003 was shipped by Nordline Freight.",
    "n02": "Nordline operates from Depot B.",
    "n03": "Depot B uses Sorter S2.",
    "n04": "Sorter S2 runs firmware from Kestrel Systems.",
    "n05": "Kestrel Systems released a faulty update on 9 November.",
    "n06": "Order 1002 was shipped by Swiftway.",
    "n07": "Swiftway operates from Depot A.",
    "n08": "Depot A uses Scanner H7.",
    "n09": "Scanner H7 runs firmware from Orbit Labs.",
    "n10": "Kestrel Foods ships chilled goods from Depot A.",
    "n11": "Depot A is managed by Priya Nair.",
    "n12": "Depot B is managed by Tomas Berg.",
    "n13": "Order 1004 was shipped by NL Freight.",
    "n14": "NL Freight is a trading name of Nordline.",
    "n15": "Order 1003 was delayed by a sorter failure.",
    "n16": "Order 1004 was delayed by a sorter failure.",
    "n17": "Order 1002 was delayed by heavy snow.",
    "n18": "Order 1005 was delayed by a missing address.",
    "n19": "Order 1006 was delayed by heavy snow.",
    "n20": "Order 1008 was delayed by a sorter failure.",
}

QUESTION = "Whose software could be behind the delay of order 1003?"
CHAIN = ["n01", "n02", "n03", "n04"]  # notes needed to answer QUESTION

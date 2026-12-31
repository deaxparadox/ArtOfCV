import re
from html import escape

STATUS = {True: "matched to source", False: "not confirmed: please check"}


def card(claim: str, title: str, passage: str, quote: str,
         matched: bool) -> str:
    whole = rf"(?<!\w){re.escape(quote)}(?!\w|:\d)"
    found = re.search(whole, passage) if quote else None
    if found is None:
        shown, matched = escape(passage), False
    else:
        start, end = found.span()
        shown = (f"{escape(passage[:start])}<mark>{escape(quote)}</mark>"
                 f"{escape(passage[end:])}")
    return (f"<p>{escape(claim)} <em>{STATUS[matched]}</em></p>\n"
            f"<blockquote><cite>{escape(title)}</cite>: "
            f"{shown}</blockquote>")


if __name__ == "__main__":
    print(card("Orders close at 15:30.", "Alder handbook r2",
               "Weekday orders close at 15:30.", "close at 15:30", True))
    print(card("Orders close late.", "Uploaded note",
               "<script>steal()</script> late", "closes late", True))

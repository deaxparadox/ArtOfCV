from ch22_alder import document

doc = document()
manual, rates, chart, notices = doc

if __name__ == "__main__":
    print(notices.get_text())


if __name__ == "__main__":
    for left in (True, False):
        words = [w for x0, y0, _, _, w, *_ in notices.get_text("words")
                 if (x0 < 200) == left and y0 > 50]
        print(" ".join(words))


if __name__ == "__main__":
    print(rates.get_text().split())


if __name__ == "__main__":
    print(chart.get_text().split("\n")[:-1])
    print(manual.get_text().split("\n")[:-1])

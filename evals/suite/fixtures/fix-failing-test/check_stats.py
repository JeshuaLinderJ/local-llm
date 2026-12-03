from stats import last

assert last([1, 2, 3]) == 3, f"last([1, 2, 3]) returned {last([1, 2, 3])}"
assert last([7]) == 7, f"last([7]) returned {last([7])}"
print("ok")

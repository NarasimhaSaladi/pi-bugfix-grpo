"""Correct reference functions. Each entry: source and the inputs used by the hidden tests.

Expected outputs are computed from the reference, so inputs are the only thing written by hand.
"""

FUNCTIONS = {
    "clamp": ('''
def clamp(value, low, high):
    """Limit value to the inclusive range [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value
''', [[5, 0, 10], [-3, 0, 10], [12, 0, 10], [0, 0, 10], [10, 0, 10], [7, 7, 7]]),
    "count_vowels": ('''
def count_vowels(text):
    """Count the vowels (a, e, i, o, u) in text, ignoring case."""
    total = 0
    for ch in text.lower():
        if ch in "aeiou":
            total += 1
    return total
''', [["hello"], [""], ["AEIOU"], ["rhythm"], ["Programming Language"]]),
    "running_sum": ('''
def running_sum(numbers):
    """Return a list whose i-th item is the sum of numbers[0] to numbers[i]."""
    result = []
    total = 0
    for n in numbers:
        total = total + n
        result.append(total)
    return result
''', [[[1, 2, 3]], [[]], [[5]], [[-1, 1, -1, 1]], [[10, -20, 30]]]),
    "is_prime": ('''
def is_prime(n):
    """Return True if n is a prime number, otherwise False."""
    if n < 2:
        return False
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 1
    return True
''', [[0], [1], [2], [3], [4], [9], [17], [25], [49], [97], [91]]),
    "second_largest": ('''
def second_largest(numbers):
    """Return the second largest distinct value, or None if there is none."""
    unique = sorted(set(numbers))
    if len(unique) < 2:
        return None
    return unique[-2]
''', [[[1, 2, 3]], [[3, 3, 3]], [[]], [[5, 4]], [[9, 9, 8, 1]], [[-1, -5, -3]]]),
    "chunk_list": ('''
def chunk_list(items, size):
    """Split items into consecutive lists of length size; the last may be shorter."""
    chunks = []
    start = 0
    while start < len(items):
        chunks.append(items[start:start + size])
        start = start + size
    return chunks
''', [[[1, 2, 3, 4, 5], 2], [[], 3], [[1, 2, 3], 3], [[1, 2, 3, 4], 1], [[1, 2], 5]]),
    "binary_search": ('''
def binary_search(items, target):
    """Return the index of target in the sorted list items, or -1 if absent."""
    low = 0
    high = len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
''', [[[1, 3, 5, 7], 7], [[1, 3, 5, 7], 1], [[1, 3, 5, 7], 4], [[], 1], [[2], 2], [[1, 2, 3, 4, 5, 6], 5]]),
    "roman_to_int": ('''
def roman_to_int(text):
    """Convert a valid Roman numeral to an integer."""
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, ch in enumerate(text):
        value = values[ch]
        if i + 1 < len(text) and values[text[i + 1]] > value:
            total -= value
        else:
            total += value
    return total
''', [["III"], ["IV"], ["IX"], ["LVIII"], ["MCMXCIV"], ["XL"], ["D"]]),
    "longest_run": ('''
def longest_run(items):
    """Return the length of the longest run of equal consecutive items."""
    best = 0
    current = 0
    previous = None
    for item in items:
        if current > 0 and item == previous:
            current += 1
        else:
            current = 1
        previous = item
        best = max(best, current)
    return best
''', [[[1, 1, 2]], [[]], [[1, 2, 3]], [[4, 4, 4, 4]], [[1, 2, 2, 2, 1, 1]]]),
    "fizz_label": ('''
def fizz_label(n):
    """Return 'FizzBuzz' for multiples of 15, 'Fizz' for 3, 'Buzz' for 5, else str(n)."""
    if n % 3 == 0 and n % 5 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 5 == 0:
        return "Buzz"
    return str(n)
''', [[1], [3], [5], [15], [30], [9], [20], [7]]),
    "merge_sorted": ('''
def merge_sorted(left, right):
    """Merge two sorted lists into one sorted list."""
    merged = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    return merged + left[i:] + right[j:]
''', [[[1, 3], [2, 4]], [[], [1]], [[1], []], [[1, 2, 9], [3, 4]], [[5], [1, 2, 3]], [[1, 1], [1]]]),
    "moving_average": ('''
def moving_average(numbers, window):
    """Return the averages of every full window of consecutive numbers."""
    result = []
    for start in range(len(numbers) - window + 1):
        part = numbers[start:start + window]
        result.append(sum(part) / window)
    return result
''', [[[1, 2, 3, 4], 2], [[4, 8], 2], [[1], 2], [[2, 4, 6], 1], [[3, 6, 9, 12], 3]]),
    "is_leap_year": ('''
def is_leap_year(year):
    """Return True for Gregorian leap years."""
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
''', [[2000], [1900], [2024], [2023], [2100], [2400], [4]]),
    "digit_sum": ('''
def digit_sum(n):
    """Return the sum of the decimal digits of n, ignoring its sign."""
    n = abs(n)
    total = 0
    while n > 0:
        total += n % 10
        n = n // 10
    return total
''', [[0], [7], [123], [-45], [9999], [1000]]),
    "balanced": ('''
def balanced(text):
    """Return True if the round brackets in text are balanced."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0
''', [["()"], ["(()"], [")("], [""], ["a(b)c(d(e))"], ["())"]]),
    "gcd": ('''
def gcd(a, b):
    """Return the greatest common divisor of two non-negative integers."""
    while b != 0:
        a, b = b, a % b
    return a
''', [[12, 8], [7, 3], [0, 5], [5, 0], [100, 75], [9, 9]]),
    "caesar": ('''
def caesar(text, shift):
    """Shift lowercase letters forward by shift, wrapping around; keep other characters."""
    result = ""
    for ch in text:
        if "a" <= ch <= "z":
            result += chr((ord(ch) - 97 + shift) % 26 + 97)
        else:
            result += ch
    return result
''', [["abc", 1], ["xyz", 3], ["hello world", 0], ["Az-a", 2], ["", 5], ["zebra", 26]]),
    "max_profit": ('''
def max_profit(prices):
    """Return the best profit from buying once and selling later, or 0."""
    best = 0
    lowest = None
    for price in prices:
        if lowest is None or price < lowest:
            lowest = price
        best = max(best, price - lowest)
    return best
''', [[[7, 1, 5, 3, 6, 4]], [[7, 6, 4]], [[]], [[1, 2]], [[3, 8, 1, 4]]]),
    "rotate_right": ('''
def rotate_right(items, steps):
    """Rotate items to the right by steps places."""
    if len(items) == 0:
        return []
    steps = steps % len(items)
    split = len(items) - steps
    return items[split:] + items[:split]
''', [[[1, 2, 3, 4], 1], [[1, 2, 3], 3], [[], 2], [[1, 2, 3], 4], [[1, 2, 3, 4, 5], 2], [[9], 7]]),
    "word_lengths": ('''
def word_lengths(text, minimum):
    """Return the lengths of the words in text that have at least minimum letters."""
    lengths = []
    for word in text.split():
        if len(word) >= minimum:
            lengths.append(len(word))
    return lengths
''', [["a bb ccc", 2], ["", 1], ["one two three", 4], ["hi there you", 3], ["same size", 4]]),
    "bubble_sort": ('''
def bubble_sort(items):
    """Return a new list with items in ascending order."""
    result = list(items)
    for end in range(len(result) - 1, 0, -1):
        for i in range(end):
            if result[i] > result[i + 1]:
                result[i], result[i + 1] = result[i + 1], result[i]
    return result
''', [[[3, 1, 2]], [[]], [[1]], [[5, 4, 3, 2, 1]], [[2, 2, 1]], [[1, 9, 3, 7]]]),
    "grade": ('''
def grade(score):
    """Return 'A' for 90 or more, 'B' for 75 or more, 'C' for 50 or more, else 'F'."""
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 50:
        return "C"
    return "F"
''', [[95], [90], [89], [75], [74], [50], [49], [0], [91], [76], [51]]),
    "transpose": ('''
def transpose(matrix):
    """Swap the rows and columns of a rectangular matrix."""
    if len(matrix) == 0:
        return []
    result = []
    for col in range(len(matrix[0])):
        row = []
        for line in matrix:
            row.append(line[col])
        result.append(row)
    return result
''', [[[[1, 2], [3, 4]]], [[]], [[[1, 2, 3]]], [[[1], [2]]], [[[1, 2, 3], [4, 5, 6]]]]),
    "count_pairs": ('''
def count_pairs(numbers, target):
    """Count index pairs i < j whose values add up to target."""
    count = 0
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if numbers[i] + numbers[j] == target:
                count += 1
    return count
''', [[[1, 2, 3, 4], 5], [[], 0], [[2, 2, 2], 4], [[1, 5], 7], [[0, 0], 0], [[3, 1], 6]]),
}

EVAL_FUNCTIONS = [
    "binary_search", "roman_to_int", "merge_sorted", "balanced", "caesar",
    "max_profit", "rotate_right", "is_prime", "count_pairs", "longest_run",
]

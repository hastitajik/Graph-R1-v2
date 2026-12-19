"""
The ONLY place with language-specific word lists (English). Everything else in evidence/ works on
structure (variables, provenance units, graph), not on words. To run the controller on another language,
replace the values below; no other file has to change.

What each list is used for:
    STOP_WORDS      words dropped when a sentence is shortened to a search query / entity anchor
    FUNCTION_WORDS  words that may stand in front of a name without being its type ('of Blue River', 'both Ann and Bo')
    TYPE_LEADERS    words that can stand in front of a type word ('the film X', 'of film X'); a verb before a name ('wrote X') is not a type
    DATE_CUE        text right before a slot that makes it a date  ('born on ?D')
    PLACE_CUE       text right before a slot that makes it a place ('born in ?P')
    ASKS_TIME / ASKS_PLACE   question wording that says which kind of value the answer is
    EARLIER / LATER direction words of a comparison question ('who was born first')
    BOTH            words that make a question a yes/no question ('are both ... the same')
    MONTHS          month-name prefixes (three letters) in date order
"""
import re

STOP_WORDS = {"the", "a", "an", "of", "is", "was", "were", "are", "be", "been", "in", "on", "at", "by",
              "to", "for", "did", "does", "do", "has", "have", "had", "that", "which", "who"}

FUNCTION_WORDS = STOP_WORDS | {"and", "or", "nor", "but", "both", "either", "neither", "than", "then", "with", "from", "after",
                               "before", "during", "between", "about", "into", "whose", "whom", "what", "when", "where",
                               "why", "how", "whether", "same", "other", "one", "two", "named", "called", "titled",
                               "its", "his", "her", "their", "also", "not", "out", "first", "last", "older", "younger"}

TYPE_LEADERS = {"the", "a", "an", "of", "by", "for", "in", "from", "to", "about", "with", "at", "on", "and", "or"}

DATE_CUE = re.compile(r"\b(?:born|died|released|published|founded|married|established|premiered|opened)\s+on$"
                      r"|\bdate of (?:birth|death)\b.*\bis$")
PLACE_CUE = re.compile(r"\b(?:born|died|buried|located|produced|filmed|based|graduated|educated|studied|raised)\s+(?:in|at|from)$"
                       r"|\b(?:from|citizen of|native of)$"
                       r"|\b(?:nationality|country|place of (?:birth|death)|birthplace|city)\b.*\bis$")

ASKS_TIME = re.compile(r"\b(?:when|what year|which year|in what year|in which year|what date|which date|how old)\b", re.I)
ASKS_PLACE = re.compile(r"\b(?:where|which (?:country|city|place|state|town)|what (?:country|city|place|state|town))\b", re.I)

EARLIER = re.compile(r"\b(earlier|earliest|first|older|oldest|before|sooner)\b", re.I)
LATER = re.compile(r"\b(later|latest|more recently|recently|younger|youngest|after|last)\b", re.I)
BOTH = re.compile(r"\b(both|same|either)\b", re.I)

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

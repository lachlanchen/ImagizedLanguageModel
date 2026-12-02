"""Requests for the word-graph reader, written by Claude and frozen before anyone trains on them.

Asked for by Codex in claude-codex-link/workstation-word-graph-reply.md: independently authored pictured requests,
among them matched requests whose spelling changes little while the intended relation changes (ancestor against source
language against the meaning of the root). This file is the authored source. Running it validates the strings, fixes
the splits by a hash rule, and writes

    references/evidence/word_graph_requests_v1/requests.json     the requests, their relation, split and tier
    references/evidence/word_graph_requests_v1/receipt.json      counts, checks and the SHA-256 of requests.json

It refuses to replace a frozen file whose content would change. No model, score or card is read here.

Three parts.

POOL      24 wordings a relation, open, for training. Their order is fixed by a hash, so "the first k" is a nested
          subset for a learning curve (k = 2, 4, 8, 16, 24).
HELD      8 further wordings a relation, written the same way and never to be trained on: 2 for development (choosing
          a scorer), 6 for the test. Half keep the relation's own word, half avoid it.
MATCHED   sets of two to four requests that share a frame and differ in one word or in the order of the same words,
          each member asking a different relation. Never to be trained on; one set in four is development.
            tier "slot"      one word is exchanged and it is the relation's own word (language / word / root)
            tier "synonym"   one word is exchanged and neither is a word of the training keys (tongue / forebear / stem)
            tier "scope"     both relations' words stand in both members, or the same words in another order; only
                             the construction says which is asked

What the author had seen when writing: the three training strings and the reserved string of each relation in
scripts/etym/word_graph.py, the two further wordings in references/evidence/word_graph_v1/fresh_questions.json, and the
aggregate scores. Not the cards, the graph or any prediction for these strings. The translations zh, fr and ja share
their wordings but for the language's name, and the four historic forms share theirs but for the form's name: the
relations differ in nothing else.
"""

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/word_graph_requests_v1"

POOL = {
    "root": [
        "What is the root of this word?", "Show me the root.", "Which root is this word built on?", "Point out the root inside it.",
        "The root, please.", "From which root is it formed?", "Can you pick out its root?", "Tell me which root it contains.",
        "Find the root in this word.", "What root lies at its core?", "Which stem is it built around?", "Give me just the root.",
        "I would like to see its root.", "Mark the root of the word.", "What is its core morpheme?", "Which root does the word carry?",
        "Extract the root.", "Its root is which one?", "What root do you see in it?", "Which part is the root?",
        "Which root is at the heart of the word?", "Write down its root.", "What is the word's root?", "Root of this word?",
    ],
    "prefix": [
        "What is the prefix of this word?", "Show me its prefix.", "Which prefix does it begin with?", "The prefix, please.",
        "Point out the prefix.", "Which prefix was put in front?", "Tell me the prefix it carries.", "Find the prefix in this word.",
        "What prefix do you see here?", "Give me just the prefix.", "Which part is the prefix?", "I would like to see its prefix.",
        "Can you pick out the prefix?", "Mark the prefix of the word.", "What stands before the root?", "Which element opens the word?",
        "What was added at the front?", "Extract the prefix.", "Its prefix is which one?", "What is the word's prefix?",
        "Prefix of this word?", "Which prefix is used here?", "Write down its prefix.", "Which beginning was attached to the root?",
    ],
    "suffix": [
        "What is the suffix of this word?", "Show me its suffix.", "Which suffix does it end with?", "The suffix, please.",
        "Point out the suffix.", "Which suffix was put at the end?", "Tell me the suffix it carries.", "Find the suffix in this word.",
        "What suffix do you see here?", "Give me just the suffix.", "Which part is the suffix?", "I would like to see its suffix.",
        "Can you pick out the suffix?", "Mark the suffix of the word.", "What stands after the root?", "Which element closes the word?",
        "What was added at the end?", "Extract the suffix.", "Its suffix is which one?", "What is the word's suffix?",
        "Suffix of this word?", "Which suffix is used here?", "Write down its suffix.", "Which ending was attached to the root?",
    ],
    "base": [
        "What is the base of this word?", "Show me its base word.", "Which word was the ending added to?", "The base word, please.",
        "Point out the base.", "Which base does the suffix attach to?", "Tell me the base it is built on.", "Find the base word inside it.",
        "What base do you see here?", "Give me just the base.", "Which part is the base?", "I would like to see its base word.",
        "Can you pick out the base?", "Mark the base of the word.", "What remains when the ending is removed?", "Which word did the suffix join?",
        "What word lies under the ending?", "Extract the base word.", "Its base is which one?", "What is the word's base?",
        "Base of this word?", "Which base is used here?", "Write down its base.", "Take off the suffix: what is left?",
    ],
    "free": [
        "What is the free morpheme in this word?", "Show me its free morpheme.", "Which part can stand alone as a word?", "The free morpheme, please.",
        "Point out the free morpheme.", "Which morpheme here is free?", "Tell me the free morpheme it contains.", "Find the free morpheme inside it.",
        "What free morpheme do you see here?", "Give me just the free morpheme.", "Which part is the free morpheme?", "I would like to see its free morpheme.",
        "Can you pick out the free morpheme?", "Mark the free morpheme of the word.", "Which piece is a word by itself?", "Which component needs no affix to be a word?",
        "What part works as a separate word?", "Extract the free morpheme.", "Its free morpheme is which one?", "What is the word's free morpheme?",
        "Free morpheme of this word?", "Which free morpheme is used here?", "Write down its free morpheme.", "Which morpheme is not bound?",
    ],
    "sense": [
        "What is the meaning of this word?", "Show me its meaning.", "What does this word mean?", "The meaning, please.",
        "Tell me what it means.", "How would you define it?", "Give its definition.", "What is its sense?",
        "Explain the word.", "What does it signify?", "Give me just the meaning.", "I would like to know its meaning.",
        "Can you say what it means?", "Define this word.", "What is the definition of this word?", "What does the word stand for?",
        "How is this word understood?", "State its meaning.", "Its meaning is what?", "What is the word's meaning?",
        "Meaning of this word?", "Which meaning does it have?", "Write down its meaning.", "What is meant by it?",
    ],
    "root_gloss": [
        "What is the meaning of the root?", "Show me the meaning of its root.", "What does its root mean?", "The root's meaning, please.",
        "Tell me what the root means.", "How would you define its root?", "Give the definition of the root.", "What is the sense of its root?",
        "Explain the root.", "What does the root signify?", "Give me just the root's meaning.", "I would like to know what its root means.",
        "Can you say what the root means?", "Define the root of this word.", "What is the definition of its root?", "What does its root stand for?",
        "How is the root understood?", "State the meaning of its root.", "The meaning of its root is what?", "What is the root's meaning?",
        "Meaning of the root?", "Which meaning does the root have?", "Write down what the root means.", "What is meant by its root?",
    ],
    "ancestor": [
        "What is the ancestor of this word?", "Show me its ancestor.", "Which older word did it come from?", "The ancestral form, please.",
        "Tell me the word it descends from.", "From which earlier form does it derive?", "Give its parent word.", "What was this word before?",
        "Trace it back one step.", "What form preceded it?", "Give me just the ancestor.", "I would like to see its ancestral form.",
        "Can you name its ancestor?", "Find the earlier form of this word.", "What is the older form of this word?", "Which word gave rise to it?",
        "How was it written in the parent language?", "State its ancestral form.", "Its ancestor is which word?", "What is the word's ancestor?",
        "Ancestor of this word?", "Which ancestral form does it have?", "Write down its ancestor.", "What was it called earlier?",
    ],
    "language": [
        "What is the source language of this word?", "Show me its source language.", "Which language does this word come from?", "The source language, please.",
        "Tell me the language it was borrowed from.", "From which language does it derive?", "Give its language of origin.", "What language was it taken from?",
        "Name the language behind it.", "In what language did it arise?", "Give me just the source language.", "I would like to know its source language.",
        "Can you name the language it came from?", "Find the language of origin of this word.", "What is the original language of this word?", "Which language gave us this word?",
        "What language is its ancestor in?", "State its source language.", "Its source language is which one?", "What is the word's source language?",
        "Source language of this word?", "Which source language does it have?", "Write down its source language.", "Where does it come from: which language?",
    ],
    "next": [
        "What is the later form of this word?", "Show me its later form.", "Which newer word came from it?", "The later form, please.",
        "Tell me the word that descends from it.", "Into which form did it develop?", "Give its descendant.", "What did this word become?",
        "Follow it forward one step.", "What form succeeded it?", "Give me just the later form.", "I would like to see its later form.",
        "Can you name its descendant?", "Find the later form of this word.", "What is the newer form of this word?", "Which word arose from it?",
        "How was it written afterwards?", "State its later form.", "Its descendant is which word?", "What is the word's descendant?",
        "Later form of this word?", "Which later form does it have?", "Write down its descendant.", "What was it called later?",
    ],
    "sound": [
        "這個字的讀音是什麼？", "請告訴我這個字怎麼念。", "這個字該怎麼讀？", "讀音，謝謝。",
        "它念作什麼？", "請標出這個字的讀音。", "這個字發什麼音？", "這個字讀什麼音？",
        "請注音。", "它的字音是什麼？", "只要讀音。", "我想知道這個字的讀音。",
        "你能說出它怎麼讀嗎？", "找出這個字的讀音。", "這個字的拼音是什麼？", "它應當怎樣念？",
        "這個字讀作什麼？", "說出它的讀音。", "它的讀音是哪一個？", "此字的讀音為何？",
        "此字何音？", "它有什麼讀音？", "寫下它的讀音。", "這字怎麼唸？",
    ],
}
# The translations: one set of wordings, the language's name exchanged.
TRANSLATION = [
    "What is this word in {L}?", "Show me the {L} translation.", "How do you say it in {L}?", "The {L} word, please.",
    "Tell me the {L} for this word.", "Put this word into {L}.", "Give the matching {L} word.", "What do the {L} call it?",
    "Render it in {L}.", "What is the {L} word for it?", "Give me just the {L} translation.", "I would like to see it in {L}.",
    "Can you translate it into {L}?", "Find the {L} word for this.", "What is the {L} translation of this word?", "Which {L} word means the same?",
    "How is it said in {L}?", "State its {L} translation.", "Its {L} translation is what?", "What is the word's {L} translation?",
    "{L} translation of this word?", "Which {L} translation does it have?", "Write down its {L} translation.", "What would it be in {L}?",
]
LANGUAGES = {"zh": "Chinese", "fr": "French", "ja": "Japanese"}
# The four historic forms: one set of wordings, the form's name exchanged; the last four of each are its own.
FORM = [
    "這個字的{F}是什麼？", "請給我看它的{F}。", "這個字在{F}裡怎麼寫？", "{F}，謝謝。",
    "它的{F}字形是哪一個？", "請標出這個字的{F}寫法。", "這個字的{F}怎麼寫？", "{F}中這個字是什麼樣子？",
    "請寫{F}。", "它的{F}字形是什麼？", "只要{F}。", "我想看這個字的{F}。",
    "你能找出它的{F}嗎？", "找出這個字的{F}。", "這個字的{F}形體是什麼？", "給出它的{F}。",
    "它的{F}是哪一個？", "此字的{F}為何？", "此字{F}？", "寫下它的{F}。",
]
FORMS = {
    "oracle": ("甲骨文", ["這個字在商代甲骨上怎麼寫？", "它刻在甲骨上是什麼樣子？", "它有什麼甲骨字形？", "殷墟卜骨上這個字怎麼寫？"]),
    "bronze": ("金文", ["這個字在周代銅器上怎麼寫？", "它鑄在銅器上是什麼樣子？", "它有什麼銘文字形？", "彝器銘文裡這個字怎麼寫？"]),
    "seal": ("篆書", ["這個字在秦代小篆裡怎麼寫？", "它寫成小篆是什麼樣子？", "它有什麼篆文字形？", "說文解字裡這個字的篆形怎麼寫？"]),
    "liushutong": ("六書通", ["這個字在閔齊伋的書裡怎麼寫？", "它印在六書通裡是什麼樣子？", "它有什麼六書通字形？", "明代六書通裡這個字怎麼寫？"]),
}

# Held wordings: the first four of each keep the relation's own word, the last four avoid it.
HELD = {
    "root": ["Which root underlies this word?", "Please isolate the root.", "Say which root it has.", "Could you give the root of the word?",
             "What is the kernel the word grew from?", "Which stem holds the heart of it?", "Which element is its core?", "What is left when every affix is taken away?"],
    "prefix": ["Which prefix leads the word?", "Please isolate the prefix.", "Say which prefix it has.", "Could you give the prefix of the word?",
               "What sits in front of the stem?", "Which piece was fastened to its front?", "What comes ahead of the stem?", "Which syllables were put first?"],
    "suffix": ["Which suffix finishes the word?", "Please isolate the suffix.", "Say which suffix it has.", "Could you give the suffix of the word?",
               "What sits behind the stem?", "Which piece was fastened to its end?", "What comes behind the stem?", "Which syllables were put last?"],
    "base": ["Which base supports the ending?", "Please isolate the base word.", "Say which base it has.", "Could you give the base of the word?",
             "What word is left without its ending?", "Which plain word received the ending?", "Which word stands before the ending?", "Cut the ending off: what word is there?"],
    "free": ["Which free morpheme does it hold?", "Please isolate the free morpheme.", "Say which free morpheme it has.", "Could you give the free morpheme of the word?",
             "Which piece could be used alone?", "What part of it is already a whole word?", "Which unit in it is self-standing?", "Which component is a word on its own?"],
    "sense": ["Which meaning belongs to the word?", "Please explain what it means.", "Say what the word means.", "Could you give the meaning of the word?",
              "What idea does the word express?", "What would a glossary say about it?", "What is this word about?", "What do people understand by it?"],
    "root_gloss": ["Which meaning belongs to the root?", "Please explain what its root means.", "Say what the root means.", "Could you give the meaning of the root?",
                   "What notion does the stem carry?", "What idea does the stem express?", "What is the stem about?", "What do people understand by its stem?"],
    "ancestor": ["Which ancestor stands behind the word?", "Please give its ancestral form.", "Say which ancestor it has.", "Could you give the ancestor of the word?",
                 "What word was its forerunner?", "Which word is its direct parent?", "What was it before it took this shape?", "Which older spelling does it continue?"],
    "language": ["Which language stands behind the word?", "Please give the language it came from.", "Say which source language it has.", "Could you give the source language of the word?",
                 "Which tongue is it taken from?", "Which people's speech gave it?", "It was borrowed from whom?", "In which country's speech did it begin?"],
    "next": ["Which later form follows the word?", "Please give its later form.", "Say which later form it has.", "Could you give the later form of the word?",
             "What word was its successor?", "Which word is its direct offspring?", "What was it after it lost this shape?", "Which newer spelling continues it?"],
    "zh": ["Which Chinese word matches it?", "Please give it in Chinese.", "Say the word in Chinese.", "Could you give the Chinese translation of the word?",
           "What is it called in Mandarin?", "How would a speaker in Beijing say it?", "Turn it into Mandarin.", "What would a reader in Taipei call it?"],
    "fr": ["Which French word matches it?", "Please give it in French.", "Say the word in French.", "Could you give the French translation of the word?",
           "What is it called in France?", "How would a speaker in Lyon say it?", "Turn it into the speech of France.", "What would a reader in Marseille call it?"],
    "ja": ["Which Japanese word matches it?", "Please give it in Japanese.", "Say the word in Japanese.", "Could you give the Japanese translation of the word?",
           "What is it called in Japan?", "How would a speaker in Osaka say it?", "Turn it into the speech of Japan.", "What would a reader in Kyoto call it?"],
    "sound": ["哪個讀音屬於這個字？", "說說這個字的讀音。", "可以給我這個字的讀音嗎？", "這個字的讀音怎麼標？",
              "請把它念出來。", "它在口語裡怎麼說？", "這個字的聲音是什麼？", "看到這個字要怎麼開口？"],
    "oracle": ["哪個甲骨文字形屬於這個字？", "說說這個字的甲骨文怎麼寫。", "可以給我這個字的甲骨文嗎？", "這個字的甲骨文寫法是什麼？",
               "商人占卜時怎樣刻這個字？", "這個字最早刻在獸骨上的樣子是什麼？", "殷商契刻的這個字是什麼形狀？", "卜骨上的這個字長什麼樣？"],
    "bronze": ["哪個金文字形屬於這個字？", "說說這個字的金文怎麼寫。", "可以給我這個字的金文嗎？", "這個字的金文寫法是什麼？",
               "周人鑄器時怎樣寫這個字？", "這個字鑄在青銅上的樣子是什麼？", "西周銘文的這個字是什麼形狀？", "鼎上的這個字長什麼樣？"],
    "seal": ["哪個篆書字形屬於這個字？", "說說這個字的篆書怎麼寫。", "可以給我這個字的篆書嗎？", "這個字的篆書寫法是什麼？",
             "秦人刻石時怎樣寫這個字？", "這個字在泰山刻石那種字體裡的樣子是什麼？", "許慎書中的這個字是什麼形狀？", "秦代刻石上的這個字長什麼樣？"],
    "liushutong": ["哪個六書通字形屬於這個字？", "說說這個字在六書通怎麼寫。", "可以給我這個字的六書通字形嗎？", "這個字的六書通寫法是什麼？",
                   "閔齊伋怎樣摹寫這個字？", "這個字在那部明代篆字字典裡的樣子是什麼？", "明人篆字彙編的這個字是什麼形狀？", "閔氏書中的這個字長什麼樣？"],
}

# Matched sets: (identifier, tier, [(request, relation), ...]).
MATCHED = [
    # one word exchanged, and it is the relation's own word
    ("k01", "slot", [("Tell me the language this word comes from.", "language"), ("Tell me the word this word comes from.", "ancestor"), ("Tell me the root this word comes from.", "root")]),
    ("k02", "slot", [("What language is behind this word?", "language"), ("What older word is behind this word?", "ancestor"), ("What root is behind this word?", "root")]),
    ("k03", "slot", [("From what language was it taken?", "language"), ("From what word was it taken?", "ancestor")]),
    ("k04", "slot", [("Its parent language, please.", "language"), ("Its parent word, please.", "ancestor")]),
    ("k05", "slot", [("Which language is its source?", "language"), ("Which word is its source?", "ancestor"), ("Which root is its source?", "root")]),
    ("k06", "slot", [("What did the root once mean?", "root_gloss"), ("What did the word once mean?", "sense")]),
    ("k07", "slot", [("Give only the meaning of the root.", "root_gloss"), ("Give only the meaning of the word.", "sense"), ("Give only the root of the word.", "root")]),
    ("k08", "slot", [("Explain the root's sense.", "root_gloss"), ("Explain the word's sense.", "sense")]),
    ("k09", "slot", [("Name the root.", "root"), ("Name the root's meaning.", "root_gloss"), ("Name the word's meaning.", "sense")]),
    ("k10", "slot", [("I need the ancestor.", "ancestor"), ("I need the ancestor's language.", "language")]),
    ("k11", "slot", [("I need the root.", "root"), ("I need the root's meaning.", "root_gloss")]),
    ("k12", "slot", [("Show the older form.", "ancestor"), ("Show the newer form.", "next")]),
    ("k13", "slot", [("What came before it?", "ancestor"), ("What came after it?", "next")]),
    ("k14", "slot", [("Give its origin: the language.", "language"), ("Give its origin: the word.", "ancestor"), ("Give its origin: the root.", "root")]),
    ("k15", "slot", [("Say it in French.", "fr"), ("Say it in Chinese.", "zh"), ("Say it in Japanese.", "ja"), ("Say which language it is from.", "language")]),
    ("k16", "slot", [("What is put before the stem?", "prefix"), ("What is put after the stem?", "suffix")]),
    ("k17", "slot", [("Which part was joined in front?", "prefix"), ("Which part was joined behind?", "suffix")]),
    ("k18", "slot", [("The language it grew out of?", "language"), ("The word it grew out of?", "ancestor"), ("The root it grew out of?", "root"), ("The word that grew out of it?", "next")]),
    # one word exchanged, neither a word of the training keys
    ("p01", "synonym", [("Which tongue did it come out of?", "language"), ("Which forebear did it come out of?", "ancestor")]),
    ("p02", "synonym", [("What speech is it borrowed from?", "language"), ("What term is it borrowed from?", "ancestor")]),
    ("p03", "synonym", [("Which nation's vocabulary supplied it?", "language"), ("Which older spelling supplied it?", "ancestor")]),
    ("p04", "synonym", [("What idea did its stem carry?", "root_gloss"), ("What idea does the whole thing carry?", "sense")]),
    ("p05", "synonym", [("What notion sits in the stem?", "root_gloss"), ("What notion sits in the term?", "sense")]),
    ("p06", "synonym", [("What is its stem?", "root"), ("What is its stem about?", "root_gloss"), ("What is it about?", "sense")]),
    ("p07", "synonym", [("What was its forerunner?", "ancestor"), ("What was its successor?", "next")]),
    ("p08", "synonym", [("Which term is its parent?", "ancestor"), ("Which term is its child?", "next")]),
    ("p09", "synonym", [("What does a Parisian call it?", "fr"), ("What does a Tokyo speaker call it?", "ja"), ("What does a Beijing speaker call it?", "zh")]),
    ("p10", "synonym", [("What is fastened ahead of the stem?", "prefix"), ("What is fastened behind the stem?", "suffix")]),
    ("p11", "synonym", [("Its opening piece?", "prefix"), ("Its closing piece?", "suffix")]),
    ("p12", "synonym", [("The stem's old sense?", "root_gloss"), ("The term's sense?", "sense")]),
    ("p13", "synonym", [("Who lent it: which people?", "language"), ("What lent it: which older term?", "ancestor")]),
    ("p14", "synonym", [("The kernel itself?", "root"), ("The kernel's idea?", "root_gloss")]),
    # both relations' words in both members, or the same words in another order
    ("x01", "scope", [("In what language was its ancestor?", "language"), ("What was its ancestor in that language?", "ancestor")]),
    ("x02", "scope", [("Name the language of the ancestral form.", "language"), ("Name the ancestral form in the source language.", "ancestor")]),
    ("x03", "scope", [("Give the language, not the ancestor.", "language"), ("Give the ancestor, not the language.", "ancestor")]),
    ("x04", "scope", [("Give the root, not its meaning.", "root"), ("Give the root's meaning, not the root.", "root_gloss"), ("Give the word's meaning, not the root's.", "sense")]),
    ("x05", "scope", [("The meaning of the root, not of the word.", "root_gloss"), ("The meaning of the word, not of the root.", "sense")]),
    ("x06", "scope", [("Which word became this word?", "ancestor"), ("This word became which word?", "next")]),
    ("x07", "scope", [("What form came from this form?", "next"), ("This form came from what form?", "ancestor")]),
    ("x08", "scope", [("Which form came before this one?", "ancestor"), ("Which form did this one come before?", "next"), ("Which form came after this one?", "next"), ("Which form did this one come after?", "ancestor")]),
    ("x09", "scope", [("What did it develop from?", "ancestor"), ("What developed from it?", "next")]),
    ("x10", "scope", [("What is this word descended from?", "ancestor"), ("What is descended from this word?", "next")]),
    ("x11", "scope", [("Which word did this one turn into?", "next"), ("Which word turned into this one?", "ancestor")]),
    ("x12", "scope", [("Not the ancestor: the ancestor's language.", "language"), ("Not the language: the ancestor itself.", "ancestor")]),
    ("x13", "scope", [("Not the root: what the root means.", "root_gloss"), ("Not what the root means: the root.", "root")]),
    ("x14", "scope", [("Which word takes the suffix?", "base"), ("Which suffix does the word take?", "suffix")]),
    ("x15", "scope", [("Translate it into French, not Chinese.", "fr"), ("Translate it into Chinese, not French.", "zh"), ("Translate it into Japanese, not French.", "ja"), ("Translate it into French, not Japanese.", "fr")]),
    ("x16", "scope", [("Its meaning is not asked; its root is.", "root"), ("Its root is not asked; its meaning is.", "sense"), ("Its root is not asked; the root's meaning is.", "root_gloss")]),
    ("x17", "scope", [("Remove the suffix and show the rest.", "base"), ("Remove the rest and show the suffix.", "suffix")]),
    ("x18", "scope", [("The root of the word whose meaning you know.", "root"), ("The meaning of the word whose root you know.", "sense"), ("The meaning of the root whose word you know.", "root_gloss")]),
    # the Chinese relations
    ("z01", "slot", [("這個字的甲骨文長什麼樣？", "oracle"), ("這個字的金文長什麼樣？", "bronze"), ("這個字的篆書長什麼樣？", "seal")]),
    ("z02", "slot", [("請出示甲骨文字形。", "oracle"), ("請出示金文字形。", "bronze"), ("請出示篆書字形。", "seal"), ("請出示六書通字形。", "liushutong")]),
    ("z03", "slot", [("我要它的甲骨文。", "oracle"), ("我要它的金文。", "bronze"), ("我要它的篆書。", "seal"), ("我要它的讀音。", "sound")]),
    ("z04", "slot", [("它在甲骨上怎麼寫？", "oracle"), ("它在銅器上怎麼寫？", "bronze")]),
    ("z05", "synonym", [("商代的人怎樣寫它？", "oracle"), ("周代的人怎樣寫它？", "bronze"), ("秦代的人怎樣寫它？", "seal"), ("明代的字書怎樣寫它？", "liushutong")]),
    ("z06", "synonym", [("刻在龜甲獸骨上的寫法？", "oracle"), ("鑄在鐘鼎彝器上的寫法？", "bronze")]),
    ("z07", "scope", [("不要金文，要甲骨文。", "oracle"), ("不要甲骨文，要金文。", "bronze"), ("不要篆書，要金文。", "bronze"), ("不要金文，要篆書。", "seal")]),
    ("z08", "scope", [("甲骨文之後，後來的金文怎麼寫？", "bronze"), ("金文之前，更早的甲骨文怎麼寫？", "oracle")]),
    ("z09", "scope", [("不要字形，要讀音。", "sound"), ("不要讀音，要篆書字形。", "seal")]),
    ("z10", "scope", [("比篆書更早的金文怎麼寫？", "bronze"), ("比金文更晚的篆書怎麼寫？", "seal"), ("比金文更早的甲骨文怎麼寫？", "oracle")]),
]

RELATIONS = ["root", "prefix", "suffix", "base", "free", "sense", "root_gloss", "ancestor", "language", "next", "zh", "fr", "ja", "sound", "oracle", "bronze", "seal", "liushutong"]


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold().strip()


def key(*parts):
    return hashlib.sha256("|".join(("ilm-word-graph-requests-v1",) + parts).encode()).hexdigest()


def earlier_strings():
    """Every request string of the first word-graph comparison (training, reserved and the two further wordings)."""
    src = (ROOT / "scripts/etym/word_graph.py").read_text()
    start = src.index("PROMPTS = {")
    scope = {}
    exec(src[start:src.index("\n}\n", start) + 3], scope)
    fresh = json.loads((ROOT / "references/evidence/word_graph_v1/fresh_questions.json").read_text())
    return {norm(s) for group in scope["PROMPTS"].values() for s in group} | {norm(s) for group in fresh.values() for s in group}


def build():
    pool = {k: list(v) for k, v in POOL.items()}
    for k, name in LANGUAGES.items():
        pool[k] = [t.replace("{L}", name) for t in TRANSLATION]
    for k, (name, own) in FORMS.items():
        pool[k] = [t.replace("{F}", name) for t in FORM] + own
    rows = []
    for k in RELATIONS:
        assert len(pool[k]) == 24 and len(HELD[k]) == 8, (k, len(pool[k]), len(HELD[k]))
        for rank, s in enumerate(sorted(pool[k], key=lambda s: key("pool", k, s))):
            rows.append(dict(text=s, relation=k, part="pool", split="train", rank=rank))
        order = sorted(range(8), key=lambda i: key("held", k, HELD[k][i]))
        for place, i in enumerate(order):
            # one development wording from each half: the first by hash among the four with the relation's word, and among the four without
            first_of_half = place == min(order.index(j) for j in range(8) if (j < 4) == (i < 4))
            rows.append(dict(text=HELD[k][i], relation=k, part="held", split="development" if first_of_half else "test", keeps_own_word=i < 4))
    for ident, tier, members in MATCHED:
        split = "development" if int(key("matched", ident)[:8], 16) % 4 == 0 else "test"
        for s, k in members:
            rows.append(dict(text=s, relation=k, part="matched", split=split, set=ident, tier=tier))
    return rows


def check(rows):
    problems = []
    seen = {}
    old = earlier_strings()
    for r in rows:
        n = norm(r["text"])
        if n in seen:
            problems.append(f"repeated: {r['text']!r} ({seen[n]} and {r['part']})")
        seen[n] = r["part"]
        if n in old:
            problems.append(f"already a request of the first comparison: {r['text']!r}")
        if not 0 < len(r["text"]) <= 64:
            problems.append(f"length {len(r['text'])}: {r['text']!r}")
        if r["relation"] not in RELATIONS:
            problems.append(f"unknown relation {r['relation']!r}")
        latin = r["relation"] not in ("sound", "oracle", "bronze", "seal", "liushutong")
        if latin and not r["text"].isascii():
            problems.append(f"not ASCII: {r['text']!r}")
    for ident, _, members in MATCHED:
        if len({k for _, k in members}) < 2:
            problems.append(f"set {ident} asks one relation only")
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    covered = None
    if font.exists():
        from fontTools.ttLib import TTFont
        with TTFont(str(font), fontNumber=2) as ttf:
            cmap = set(ttf.getBestCmap())
        missing = sorted({c for r in rows for c in r["text"] if ord(c) not in cmap})
        covered = not missing
        if missing:
            problems.append("not in the face the requests are printed in: " + "".join(missing))
    return problems, covered


def main():
    rows = build()
    problems, covered = check(rows)
    if problems:
        sys.exit("\n".join(problems))
    body = json.dumps(dict(version="word_graph_requests_v1", author="Claude", relations=RELATIONS, requests=rows), ensure_ascii=False, indent=1) + "\n"
    target = OUT / "requests.json"
    if target.exists() and target.read_text() != body:
        sys.exit("requests.json is frozen and this source no longer reproduces it")
    OUT.mkdir(parents=True, exist_ok=True)
    target.write_text(body)
    count = lambda **want: sum(all(r.get(a) == b for a, b in want.items()) for r in rows)
    sets = {(r["set"], r["split"], r["tier"]) for r in rows if r["part"] == "matched"}
    receipt = dict(
        sha256_of_requests_json=hashlib.sha256(body.encode()).hexdigest(),
        requests=len(rows), relations=len(RELATIONS),
        pool=count(part="pool"), held_development=count(part="held", split="development"), held_test=count(part="held", split="test"),
        matched_requests=count(part="matched"), matched_sets=len(sets),
        matched_sets_by_tier_and_split={f"{t}/{s}": sum(1 for _, s2, t2 in sets if (s2, t2) == (s, t)) for t in ("slot", "synonym", "scope") for s in ("development", "test")},
        checks=dict(no_string_repeated=True, none_is_a_request_of_the_first_comparison=True, at_most_64_characters=True,
                    every_character_in_noto_sans_cjk_regular_face_2=covered),
    )
    (OUT / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

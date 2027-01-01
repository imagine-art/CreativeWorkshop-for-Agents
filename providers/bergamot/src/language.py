"""The languages, and which one a text is in."""
import html
import re
import unicodedata

from captions import TAG

NAMES = {"ar": "Arabic", "bn": "Bengali", "de": "German", "en": "English", "es": "Spanish", "fr": "French", "hi": "Hindi", "id": "Indonesian", "it": "Italian",
         "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese"}
# Words that hardly any sentence does without. Each counts less when other languages have it too.
COMMON = {
    "en": "the and to of a in is it you that for on are was with this have not we my they he she what your but be at so do i'm it's don't",
    "es": "el la de que y en un una los las es por con para no se lo del al está pero como más muy yo mi su qué esto hay",
    "pt": "o a de que e em um uma os as é por com para não se do da no na está mas como mais muito eu meu seu isso você são",
    "fr": "le la les de des et est un une en que qui pour pas ne je tu il elle nous vous ce dans sur avec mais c'est au du on plus j'ai",
    "it": "il la di che e un una le gli è per con non si del della sono ma come più io mio questo nel lo ho ha i mi cosa anche",
    "de": "der die das und ist ein eine nicht ich du er sie es wir ihr zu mit auf für von den dem im aber auch was so wie war hat",
    "tr": "bir ve bu için ne çok da de ben sen o var mı mi değil gibi ama daha şey evet hayır olarak kadar biz onu benim",
    "id": "yang dan di itu ini untuk dengan tidak dari ke aku saya kamu dia kami akan ada apa bisa sudah kita mereka pada adalah juga",
    "vi": "và là của không có tôi bạn một cho được này trong với người đã anh em những các để rất đi làm gì khi ở nó thì",
    # Not translated, only known so that they are not taken for one of the others.
    "nl": "de het een van ik niet is dat je en op te zijn met voor maar wat hij er ook aan heb naar mijn waar",
    "sv": "och att det som en är jag inte på för med har du vi av den till om han hon var kan vad",
    "pl": "nie się na jest to że co jak ale tak mnie do z w i ja ty czy już tylko mi go jestem",
    "ro": "și nu este un o să cu pe care ce mai la din pentru sunt am ai eu în e că dar"}


def words(text):
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", html.unescape(TAG.sub(" ", text)).replace("’", "'").lower())


# Words that tell short texts in Cyrillic letters apart, and those of the neighbours of Russian.
RUSSIAN = set("привет что это как нет да и не я ты мы вы он она они оно где когда кто почему если или только уже для от меня тебя его её нас вас был была было есть хорошо спасибо пожалуйста здравствуйте очень дела так там тут здесь".split())
OTHERS = set("що це як ні та й є де коли хто чому якщо або тільки вже від мене його був була було добре дякую привіт дуже справи гэта што яна яны але калі дзе вельмі добра дзякуй прывітанне "
             "е се си съм са това този какво къде кога защо ще за със добре благодаря здравей аз тя то той не си шта како није сам је на у".split()) - RUSSIAN


def _cyrillic(low):
    """Ukrainian, Russian, or nothing when it could be a language that this tool does not translate."""
    if re.search("[ўјљњћђќѓѕџәғқңөұүһҳҷӣӯ]", low):          # Belarusian, Serbian, Macedonian, Kazakh and others
        return ""
    ukrainian, russian = len(re.findall("[іїєґ]", low)), len(re.findall("[ыэё]", low))
    if ukrainian > 5 * russian:
        # Belarusian has і too, but neither и nor щ.
        return "uk" if re.search("[їєґищ]", low) else ""
    if ukrainian and russian <= 5 * ukrainian:
        return ""
    found = words(low)
    ours, other = sum(word in RUSSIAN for word in found), sum(word in OTHERS for word in found)
    return "ru" if (russian or ours) and ours >= other else ""


def guess(text):
    """The code of the language, or an empty string when it is not clear."""
    text = html.unescape(TAG.sub(" ", text))
    letters = [letter for letter in text if letter.isalpha()]
    if not letters:
        return ""
    kinds = [unicodedata.name(letter, "").split(" ")[0] for letter in letters]
    share = {kind: kinds.count(kind) / len(kinds) for kind in set(kinds)}
    if share.get("HIRAGANA", 0) + share.get("KATAKANA", 0) > 0.1:
        return "ja"
    for kind, code in (("HANGUL", "ko"), ("CJK", "zh"), ("DEVANAGARI", "hi"), ("BENGALI", "bn")):
        if share.get(kind, 0) > 0.4:
            return code
    if share.get("ARABIC", 0) > 0.4:
        if re.search("[ٹڈڑںےھہ]", text):
            return "ur"
        return "" if re.search("[پچژگ]", text) else "ar"        # Persian and others also have these
    if share.get("CYRILLIC", 0) > 0.4:
        return _cyrillic(text.lower())
    if share.get("LATIN", 0) < 0.5:
        return ""
    found = words(text)
    lists = {code: set(line.split()) for code, line in COMMON.items()}
    score = {code: sum(1 / sum(word in other for other in lists.values()) for word in found if word in common) / len(found) for code, common in lists.items()}
    if re.search("[ışğ]", text):
        score["tr"] += 0.1
    if re.search("[ñ¿¡]", text):
        score["es"] += 0.1
    if re.search("[ãõ]", text):
        score["pt"] += 0.05
    if re.search("[ơưạảấầẩậắằặẹẻẽếềểệỉịọỏốồổộớờởợụủứừửựỳỵỷỹđ]", text.lower()):
        score["vi"] += 0.2
    best, second = sorted(score, key=score.get, reverse=True)[:2]
    return best if best in NAMES and score[best] > 0.1 and score[best] > 1.25 * score[second] else ""

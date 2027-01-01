"""Little words that say nothing about a text, for the languages that we know them for."""

WORDS = {
    "es": """a al algo algunas algunos ante antes aquel aquella aquellas aquellos aquí así aunque bien cada casi como con contra cual cuales cuando de del desde donde dos durante e el él ella ellas ellos
        en entre era eran eres es esa esas ese eso esos esta está estaba estado están estar estas este esto estos estoy fue fueron ha había haber hace hacer han hasta hay he hemos incluso la las le les lo los más
        me mi mis mientras mismo mucho muchos muy nada ni no nos nosotros nuestra nuestro o os otra otro otros para pero poco por porque pues puede pueden que qué quien quién se sea según ser si sí sido siempre
        sin sobre son soy su sus también tan tanto te tenemos tener tengo ti tiene tienen toda todas todo todos tu tú tus un una uno unos unas usted va vamos y ya yo""",
    "fr": """a à ai ainsi alors après as au aucun aussi autre autres aux avait avant avec avoir avons bien c ça car ce ceci cela ces cet cette ceux chaque chez ci comme comment d dans de depuis des dès deux
        dit doit donc dont du elle elles en encore entre es est et était étaient été être eu eux faire fait faut il ils j je jusqu l la là le les leur leurs lui m ma mais me même mêmes mes moi moins mon n ne
        ni non nos notre nous on ont ou où par parce pas peu peut plus pour pourquoi près qu quand que quel quelle quelles quels qui quoi s sa sans se selon sera ses si son sont sous sur t ta tandis te tes toi
        ton tous tout toute toutes très tu un une vers voici voilà vos votre vous y""",
    "de": """ab aber alle allem allen aller alles als also am an ander andere anderen auch auf aus bei beim bin bis bist da dabei dadurch dafür damit dann das dass daß dazu dein deine dem den denn der des
        dessen deshalb dich die dies diese diesem diesen dieser dieses dir doch dort du durch ein eine einem einen einer eines er es etwas euch euer für gegen gewesen hab habe haben hat hatte hatten hier hin
        hinter ich ihm ihn ihnen ihr ihre ihrem ihren ihrer im immer in ins ist ja jede jedem jeden jeder jedes jetzt kann kein keine keinen können könnte machen man mehr mein meine mich mir mit muss müssen nach
        nicht nichts noch nun nur ob oder ohne sehr sein seine seinem seinen seiner seit selbst sich sie sind so soll sollte sondern über um und uns unser unsere unter viel vom von vor war waren warum was weil
        welche wenn wer werde werden wie wieder will wir wird wo wurde wurden zu zum zur zwar zwischen""",
    "pt": """a à ao aos aquela aquele aqueles aqui as às assim até cada com como da das de dela dele deles depois do dos e é ela elas ele eles em entre era eram essa essas esse esses esta está estão estar
        estas estava este estes eu foi foram há isso isto já lhe mais mas me mesmo meu minha muito muitos na nas não nem no nos nós nossa nosso num numa o os ou para pela pelas pelo pelos por porque pode qual
        quando que quem se seja sem ser será seu seus são só sobre sua suas também te tem têm tenho ter teu toda todas todo todos tu tua tudo um uma umas uns vai você vocês""",
    "it": """a ad agli ai al alla alle allo anche ancora avere aveva c che chi ci cioè come con contro cosa così cui d da dagli dai dal dalla dalle degli dei del dell della delle dello di dopo dove due e è ed
        era erano essere fa fare fatto fino fra già gli ha hai hanno ho i il in io l la le lei li lo loro lui ma me mentre mi mia mie miei mio molto ne negli nei nel nella nelle no noi non nostra nostro o ogni
        per perché però più poi può qual quale quando quanto quella quelle quelli quello questa queste questi questo qui se sei senza si sì sia siamo siete solo sono sta stata stati stato su sua sue sugli sui
        sul sulla suo suoi te ti tra tu tua tuo tutta tutte tutti tutto un una uno vi voi""",
    "nl": """aan al alle alleen als altijd ander andere bij daar dan dat de deze die dit doch doen door dus een eens en er ge geen geweest haar had hadden heb hebben heeft hem het hier hij hoe hun iemand iets
        ik in is ja je jij jou jouw jullie kan kon kunnen maar me meer men met mij mijn moet moeten na naar niet niets nog nu of om omdat onder ons onze ook op over reeds te tegen toch toen tot u uit uw van
        veel voor waar want waren was wat we wel werd wie wij wil worden wordt zal ze zelf zich zij zijn zo zonder zou""",
    "ur": """آپ اب ابھی اپنا اپنی اپنے اس اسے اگر ان انہیں انہوں اور ایسا ایسی ایسے ایک بعد بھی بہت پاس پر پھر تا تک تھا تھی تھے تم تو جا جاتا جاتی جاتے جب جس جن جو جہاں جیسے چاہیے چکا چکی چکے خود دو دی دیا دیتا دیں
        دے دیے رہا رہی رہے سا ساتھ سب سکتا سکتی سکتے سے سی طرح طور کا کچھ کر کرتا کرتی کرتے کرنا کرنے کسی کو کوئی کون کہ کہا کی کیا کیوں کیونکہ کیے کے گئی گئے گا گی گیا گے لئے لیا لیکن لیے مجھے میرا میری میرے میں نہ نہیں نے
        ہم ہمارا ہماری ہمارے ہو ہوا ہوئی ہوئے ہوتا ہوتی ہوتے ہوں ہونا ہونے ہی ہیں ہے وہ وہاں یا یہ یہاں یہی""",
}


def lists(english):
    return {"en": frozenset(english)} | {name: frozenset(words.split()) for name, words in WORDS.items()}

// Compact vocabularies for language prediction and word recognition.
// Map: language vocabularies and inflections, dictionary lookup.

export type CoreLanguage = "en" | "la" | "fr" | "it" | "es" | "de";

type Inflection = readonly [ending: RegExp, lemmaEndings: readonly string[]];

export interface Lexicon {
  readonly code: CoreLanguage;
  readonly label: string;
  readonly functionWords: ReadonlySet<string>;
  readonly words: ReadonlySet<string>;
  readonly inflections: readonly Inflection[];
  readonly elisions: ReadonlySet<string>;
}

// Language vocabularies and inflections

function _lexicon(
  code: CoreLanguage, label: string, functionWords: string, common: string,
  inflections: readonly Inflection[], elisions = "",
): Lexicon {
  return {
    code, label,
    functionWords: new Set(functionWords.trim().split(/\s+/u)),
    words: new Set(common.trim().split(/\s+/u)),
    inflections, elisions: new Set(elisions.match(/\S+/gu)),
  };
}

const english = _lexicon("en", "English", `
  a about above across after against all am an and any are as at be because been before being below
  between both but by can could did do does down during each either every for from had has have he
  her here hers him his how i if in into is it its just me might more most my neither no nor not
  of off on once only or other our out over own same she should since so some still than that the
  their them then there these they this those through till to too under unless until up upon us very
  was we were what when where which while who whom whose why will with within without would you your
`, `
  afternoon already apple around away back basket beach begin bell bench bird blade boat book bridge bring
  build call came canal careful carry cat church clear climb close cloth cloud coat cold come cook corner
  count cross crows cup curtain day dead deep distant dog door drawer drew drink dry dusk early
  earth edge empty end envelope evening face fall family far fasten ferry field find fire first fish
  fleet flew floor fold follow food found fresh friend letter girl give glass go gone good grass great
  green ground grow grew gull hand hang harbor hard hear heard hedge help high hill hillside home
  hope horse house hung inside iron island keep keeper kept kettle key king knew know lake lamp landing
  last late latch lay leave led ledger left length letter lid lie life lift light line listen little
  live long look low make man march market middle midnight mist move narrow near needle net new next night
  noon note nothing now oar ocean old open outside page pale paper path people pier place point porch
  print pull put quay rain rail read ready receipt repair rest return ribbon ring rise river road roof
  rope rose round sail salt sand sat saw sea see set settle shed shelf shine ship shop shore shook
  short show side silver sky sleep slow small snow soft sound spring stair star station step stick stone
  stood stop storm stove street sun supper table take talk tea tell thank thing thread tide time today
  together told took tool town train tree turn twice wait walk wall warm watch watchman water way weather went
  west white whole wide wind window wing winter woman wooden word work world yard year
`, [
  [/'s$/u, [""]],
  [/(?:ies|ied|ier|iest)$/u, ["y"]],
  [/s$/u, [""]],
  [/es$/u, ["", "e"]],
  [/(?:ed|ing|er|est)$/u, ["", "e"]],
  [/([b-df-hj-np-tv-z])\1(?:ed|ing|er|est)$/u, ["$1"]],
  [/ly$/u, ["", "e", "le"]],
]);

const latin = _lexicon("la", "Latin", `
  a ab ac ad atque ante apud aut autem circa cis contra cum cur de dum e enim ergo est et etiam ex
  extra haec hic hoc iam ibi idem ille illi illo in inde infra inter intra ipsa ipse ita mox nam ne
  nec neque nisi non nos nunc num ob per post prae pro procul prope propter qua quam quando quare quasi que quem
  qui quia quid quidem quis quo quod quoniam saepe se sed semper si sic sine sive statim sub sunt te
  super supra tam tamen trans tunc ubi unde ut vel vero
`, `
  acer acerbus acies adsum adversus aeger aestas aeternus aetas ager agnus ago agricola
  albus alienus altus alter ambulo amicus amo amor amoenus amplus animal annus antiquus aperio apertus
  aqua aquila ara arator arbor arca arma aro ars ater aula aurum avis auxilium brevis bonus
  caelum calidus canis cano capio caput canto carmen causa cedo cena ceno centum cibus
  cinis civis civitas clarus claudo claudere clausus collis color comes cor corpus cras
  credo crudelis cultus cumulus cupio cura curro custos dea debeo decem dico dies difficilis
  dignus dirus disco diuturnus divido divisus divinus do doceo dominus domus donum duco duo durus
  eo eques equus erro es esse estis exeo fabula facio factus falsus fama familia felix femina
  fenestra ferrum fero festus filia filius finis flumen fluo fons forma fortis fortuna forum
  frater frigus fructus fuga fugio gaudeo gens genus gladius gloria gradus gratia gravis
  habeo herba heri hibernus hodie homo honor hora horreum hortus hospes hostis humanus humus
  ignis imperium incipio inimicus incola incolo ingenium insula integer intellego intro italia iter iterum
  iudex iungo ius iuvenis labor laboro lac lacus laetus lapis latus laus lectus lego lenis lente lentus
  levis lex liber libertas lignum lingua littera litus longus lucerna luceo ludus lumen luna
  lupus lux magister magnus malus mane maneo manum manus mare mater maximus medius melior mens
  mensa mercator metuo miles mille minimus miser mitto modus mons mors moveo multus mundus
  murus natus natura nauta navis nemo nemus nomen noster nox nubes nullus numerus oculus officium
  omnis onus opus orator ora orbis ordo orior os ostium ovis panis pareo pars parvus
  pastor pater pateo patria pax pecus periculum pes peto pietas pinus plenus poeta pons populus
  pono porta porto postea pratum pretium primus princeps profugus puer puella pulcher pulvis
  quaero quartus quintus quies rapio rapidus rana rarus ratio regina regnum rego remus res
  rex rideo ripa rivus rogo rosa ruber rus rusticus sacer salio salus sanguis sano
  saxum scribo secundus sedeo sedes sella semel senex sentio silva similis sol soleo solus
  somnus sonus sors species spes stella sto stratum studium sum summus surgo sus sustineo
  tabula taceo tacitus tango tardus tellus templum tempus tendo terra tertius timeo
  tollo totus trado tranquillus transeo tres tria tribus tristis troia turba turris
  ulmus umbra unus urbs urna usus utilitas utor vacuus vallis velum venio ventus
  verbum veritas verus vesper vesperi via video villa vinco vinum vir virtus vis vita vitium
  vivo voco volo volucer vox alius armarium auris aureus audio belga fatum gallia gallus litora
  eram eras erat eramus eratis erant ero eris erit erunt fui fuisti fuit fuimus fuerunt
  it eunt iit ibat ierunt tuli tulit latum abstuli volui voluit nolui noluit nolo
`, [
  [/(?:[aeiou][ms]|arum|orum|ibus|ae|a|i|o|u)$/u, ["a", "us", "um", "is", "u", ""]],
  [/(?:is|es|em|e|ium|um|ibus)$/u, ["is", "es", "e", "", "er", "os", "ex", "s"]],
  [/r(?:a[ems]?|u[ms]|i[ms]?|o[ms]?|[aeo]rum)$/u, ["er"]],
  [/nt(?:e|em|es|ibus|is|ium)$/u, ["ns"]],
  [/ct(?:e|em|es|is|ibus|ium)$/u, ["x"]],
  [/(?:[aeiu](?:bam|bas|bat|bant|mus|tis|nt|re)|[aeiu](?:m|s|t)|unt|iunt|[aue]tus|[ai]t)$/u,
    ["o", "eo", "io"]],
  [/(?:erunt|eram|erat|erant|isti|it|i)$/u, ["o", "eo", "io"]],
]);

const french = _lexicon("fr", "French", `
  à afin ainsi alors après au aucun aussi autant aux avec avant bien car ce ceci cela celles ceux ces
  cet cette chaque chez comme comment dans de dedans dehors depuis des dès derrière devant donc dont du
  durant elle elles en encore entre envers et eux ici il ils je jusqu'à la là le leur leurs les
  lorsque lui ma mais malgré me même mes moi moins mon ne ni non nos notre nous on ou où par parce
  parmi pas pendant peu plus pour pourquoi près puis quand que quel quelle qui quoi rien sa sans se
  selon ses si sinon soi son sont sous sur ta tard te tes toi ton tôt tous tout toute toutes très
  trop tu un une vers voici voilà vos votre vous y
`, `
  acheter agir aimer aller ami amour année appeler apprendre arbre arriver asseoir attendre
  aujourd'hui autre avancer avoir bain bateau battre beau beaucoup bibliothèque blanc bleu bois boire
  bon bonjour bord bouche bras bruit brun bureau café campagne cause centre certain chaise chambre
  champ chat chemin chien ciel clé coeur colline commencer comprendre compter connaître continuer contre
  côté couche couper courir court couvrir cuisine dernier descendre devenir devoir dire donner dormir
  doux droit eau école écrire écouter effet enfant enfin ensemble entrer envoyer épais entendre
  espace esprit état être faire famille femme fenêtre fermer feuille feu fille finir fleur fois
  force forêt franc frère froid gagner gare gens grand gris groupe garder hasard haut homme
  heure heureux histoire hiver humide idée île image jardin jardinier jaune jeune jour journal
  jouer justice lac lampe laisser langue large lettre lever libre lieu ligne lire lit livre loin
  long lumière lundi maison main maintenant mal malade manche marché matin mauvais milieu monde
  montagne montrer mort mur musique nature neige noir nom nord nouveau nuit observer oeil ombre
  ouvrir page pain papier parent parler partir passer pays penser perdre père personne petit peur
  pierre pied place plein pleuvoir pluie poire pont porte port porter poser pouvoir prendre premier
  présenter profond promener proche quitter raison reçu reconnaître regarder rentrer rester retenir
  retour rivière robe roche rouge route rue sable salle saluer savoir sec sentier sentir seul
  silence soeur soir soleil sombre sortir sourire soudain suivant suivre table tasse temps
  tenir terre tête tomber tombée tourner tranquille travail traverser trouver vallée venir vent
  vert vie vieux village ville vin vivre voir voix voisin voler vouloir voyage
  ai as a avons avez ont suis es est sommes êtes étais était étaient fait fais dit pris
  vont va venu vieil vieille première ouvert ouverte dû voulu pu mis vu sœur cœur œil
  dort briller longer lent suivi voyait bout
`, [
  [/[sx]$/u, [""]],
  [/e$/u, [""]],
  [/aux$/u, ["al"]],
  [/(?:ées?|és?|aient|ait|ais|ant|ons|ez|ent|era|eront|e)$/u, ["er", "ir", "re"]],
  [/(?:issaient|issait|issais|issant|issons|issez|issent)$/u, ["ir"]],
  [/(?:ement|ment)$/u, ["", "e"]],
], "c d j l m n s t qu jusqu lorsqu puisqu");

const italian = _lexicon("it", "Italian", `
  a ad al alla allo agli alle ai anche ancora avanti benché che chi ci circa cioè come
  con contro cui da dal dalla dallo dalle dai de del della dello dell dei degli delle dentro di
  dopo dove dunque durante e ed ella essa essi fa fin fino fra fu fuori gli ha hai hanno i il
  in invece io la là le lei li lo loro lui ma mai me mentre mi mio molti né ne nei nel nella
  nelle nello noi non o ogni ora oltre per perché però più poiché poi prima quale quando quanto
  quasi qui quindi se senza sia siamo si siccome solo sopra sotto su sul sulla tra tre tu tua
  un una uno verso vi voi vostro
`, `
  abitare accanto acqua adesso alba albero allora alto altro amare amico amore andare anno aprire aperto arrivare
  ascoltare aspettare attraversare avere barca basso bello bene bere bianco bicchiere bagnato blu
  bosco breve buono cadere calcio caldo cambiare camminare campagna cane cantare capire cappello
  caro carta casa cassetto castello cattivo cavallo cercare certo chiamare chiave chiedere
  chiudere città cielo cinema cinque cominciare comprare conoscere correre cortile cosa coprire
  credere dare davvero decidere dietro dire direzione diventare dolce domanda donna dormire
  entrare estate essere facile fare fattoria felice fermare festa fiore figlio finestra finire
  fiume foglia fondo forte freddo fresco fratello fronte frutto fuga fuoco gatto gente giardino
  giorno gioco girare giovane giocare giornale grande grappolo guerra guardare gusto idea
  imparare inverno isola lago lampada largo lasciare lato lavorare lavoro leggere leggero
  legno lento lettera levare libro limite lingua luce lungo luogo luna macchina madre
  male mancare mano mangiare mare marinaio mattina mercato mettere mezzo minuto mondo montagna morire
  mostrare muro nascere nave nero neve notte nome nuovo oggi occhio ombra oro
  pace padre paese pagina pane parola parte partire passare passo pavimento pensare perdere
  persona piccolo piede pietra piovere pioggia pianta pieno poco ponte porta portare porto
  posare posto prendere primavera primo profondo punto ragazzo ragione reale restare ricordare
  ridere ripetere rispondere romanzo rosso rumore sapere saltare salire saluto scappare scatola
  scegliere scuola scrivere scuro sedere secco secondo sentiero sentire sera servire silenzio
  sole sorella spazio spiegare stagione stanco stare stato stazione stella strada studio tavolo
  tazza telefono tempo tenere terra tetto tirare tornare tradurre tranquillo trasportare treno
  trovare ultimo uomo uscire usare valle vecchio vedere veloce venire vento verde vestito
  viaggio vicino vita vivere volere volo voce
  abbiamo andammo c'è chiuse disse ebbe era erano faccio fatto ho messo potuto preso sedette
  sei siete sono stava stiamo uscito va vado venne visto voglio
`, [
  [/(?:a|o|i|e)$/u, ["o", "a", "e"]],
  [/che$/u, ["ca"]],
  [/(?:av[oa]|avi|avamo|avate|avano|ai|ò|at[oaie])$/u, ["are"]],
  [/(?:ev[oa]|evi|evamo|evate|evano|é|ut[oaie])$/u, ["ere"]],
  [/(?:iv[oa]|ivi|ivamo|ivate|ivano|ì|it[oaie])$/u, ["ire"]],
  [/(?:[oaie]|ando|endo|iamo|ate|ete|ite|ano|ono)$/u, ["are", "ere", "ire"]],
  [/[ae]?mente$/u, ["o", "a", "e"]],
], "all c coll d dall dell l nell quell quest sull un");

const spanish = _lexicon("es", "Spanish", `
  a acá ahí al algo algún alguna alguno allá allí ante antes aquel aquí así aun aunque bajo bien
  cada casi como cómo con conmigo consigo contra cual cuando cuánto de del desde dentro después
  donde dos durante e el él ella ellas ellos en entre era eran es esa esas ese eso esta está
  estaba están estas este esto estos fue han hasta hay hacia hoy incluso la las le les lo los
  luego más me mediante menos mi mí mis mientras mucha mucho muy nada ni no nos nosotros o
  os otra otro para pero poco por porque pues que qué quien quién se sé sea según ser si sí sin
  sobre solo somos son su sus tal también tan tanto te tiene toda todas todo todos tras tres tu
  tú tus un una uno unas unos usted ustedes vosotros y ya yo
`, `
  abrir abierto acabar acento agua aire árbol ayudar aldea alegre alto amanecer amar amigo amor
  andar animal año aprender arar arriba arte azul bailar bajar banco barco barca barrio bastar
  beber blanco boca bosque brazo bueno buscar caballo cabeza caer café caja calle calor cama
  cambiar camino caminar campo cantar cara carne carta casa castellano centro cerca cerrar chico
  cielo ciudad claro coche cocina color comer comprar comprender conocer contar correr costa
  creer cruzar cuarto cubrir cuerpo dar deber dejar delante despacio detrás día dibujar decir
  dinero dios derecho dirección distinto dolor dormir duro echar edad edificio efecto elegir
  empezar encender encontrar entender entrar enviar escuela escuchar esperar estar estación
  extraño fácil familia favor feliz fiesta flor fondo frío frente fuego fuera ganar
  gente grande gris grupo guardar gustar hablar hacer hambre habitación hermano hijo hielo
  historia hoja hombre hora huerta idea iglesia invierno ir isla jardín jardinero juego junto
  jugar lago lámpara largo lado lavar leer leche lejos lento llamar llegar llevar libro
  libre ligero limpio lleno lluvia llave llorar luz luna madera madre mal mañana mano manera
  mar mercado mesa mes metal medir miedo mirar mojado momento monte montaña mujer mundo
  muro música nacer natural navío negar negro nevera noche niño nube nuevo nombre norte
  noticia número nunca observar oeste ofrecer oír ojo oro orilla oscuro otoño padre pago país palabra
  pan papel parar pared parque parte partido pasar paseo pájaro pedir pelo pendiente pensar
  pequeño perder perro pescado piedra pie pieza pintar pisar planta plata plaza playa pleno
  poder poner primero primavera profesar pronto probar puerto puerta pueblo puente punto
  querer quieto quitar rápido razón recibir recoger quedar recordar regalar regresar reloj
  repasar responder resto rico río roca rojo ropa romper rozar ruido rueda saber sacar
  salir sal saltar sangre seco seguir segundo seguro semana sentar sentir señal servir
  silla silencio sitio sol sombra sonreír subir suelo sur tarde taza teatro techo
  té tener terminar tierra tiempo tienda tirar tocar tomar trabajar tranquilo tren traer
  triste último usar valle vecino ventana venir ver verdad verde verano vez viajar vida
  viejo viento vista vivir volver yacer zapato
  dicho dio fui fueron has hecho hubo iba ido puse puso quise siendo sido siguió tuvo van voy
  veo veía visto vuelto venía
`, [
  [/(?:es|s)$/u, [""]],
  [/(?:as|os|a|o)$/u, ["a", "o"]],
  [/ces$/u, ["z"]],
  [/(?:ábamos|abas|aba|aban|ad[oa]s?|ando|aste|aron|amos|[oóa]|as|an)$/u, ["ar"]],
  [/(?:ía(?:mos|s|n)?|iera[sn]?|ieron|id[oa]s?|iendo|ió|[ie]|es|en|emos|imos)$/u, ["er", "ir"]],
  [/mente$/u, ["a", "e", ""]],
]);

const german = _lexicon("de", "German", `
  ab aber als also am an auch auf aus bei bin bis bist da dabei dadurch dafür damit dann das dass
  dein dem den denn der des dich die dies diese diesem diesen dieser dieses dir doch dort du durch
  ein eine einem einen einer eines er es etwas euch für ganz gegen gehabt gern hab haben hast hat
  hatte hätten hier hin hinter ich ihr ihm ihn ihnen im in indem ins ist ja je jeder jene kein
  keine kann kannst konnte lassen laut lieber man manche mehr mich mir mit morgen nach neben nein
  nicht nichts nieder nie noch nun nur ob oder ohne sehr sein seine seit selbst sich sie sind so
  soll sollte sondern sonst um und uns unser unter über vom von vor während war waren warum was
  weil weit weiter welche wem wen wenn wer werde werden wie wieder will wir wo wurde zu zum zur
  zusammen zwischen
`, `
  abend alt anfang antwort apfel arbeit arbeiten arm arzt aufstehen auge auto bahn bahnhof bald
  ball bank bauen baum bedeuten beginnen bein berg besuch bett bild billig blatt blau bleiben blume
  boden boot brauchen breit brief bringen brücke bruder buch bunt burg bus butter dach danken
  denken deutschland dicht ding dorf draußen dreimal dunkel durst ende eng entschuldigen erzählen
  essen fahren fallen familie farbe feld fenster feuer finger fisch fliegen fluss folgen
  fragen frau frei freund frisch früh frühling füllen fuß gabel garten geben geburt gefahr
  gehen geld gemüse gerade geschichte geschenk gesicht gestern glas glauben grau groß grund
  grün gut haar hafen hand hängen hart haus heben heiß heißen helfen hell hemd herbst herr
  herz heute himmel hoch hoffen holz hören hund hunger hut idee immer insel jahr
  jung junge kalt kante karte katze kaufen kellner kennen kind kino klasse kleid klein
  kochen kommen kopf krank küche kühl kurz lachen laden land lang laufen leben leder
  leer legen lehrer leicht lernen lesen leute licht lieb liegen linie links loch luft machen
  markt mann maus meer mensch meter milch minute mitte mittag mond müde musik mutter nachbar
  nacht nah name nass natur nehmen neu nord nummer öffnung öffnen oft ohr ort osten
  papier park passt pfad pferd pflanze platz post rad raten raum rechnen recht regen regnen
  reich reise reisen rennen rufen ruhig rund sagen sammeln sand satt sauber schauen scheinen
  schiff schlafen schlagen schlecht schließen schnell schnee schön schreiben schuh schule
  schwer see sehen seite setzen sicher singen sitzen sollen sommer sonne spät sprechen
  springen stadt stark stehen stein stellen stern stiefel still stock straße streifen stück
  stuhl stunde suchen süden tag tante tasse tisch tier tod tragen trinken trocken tür ufer
  uhr urlaub vater vergessen verlieren verstehen vogel vögel voll wald warten warm wasser weg welt
  wesen wiese wind winter wissen wolke wollen wort wunsch zahlen zeigen zeit zeitung ziehen
  zimmer zug
  fand gegangen gesehen gesagt gehört ging gingen kam kamen lief nahm sagte
  sang schrieb stand trug wusste zog
`, [
  [/(?:ern|en|er|em|es|n|e|s)$/u, ["", "e"]],
  [/(?:test|tet|ten|st|te|t|e)$/u, ["en", "n"]],
]);

export const LEXICONS: Readonly<Record<CoreLanguage, Lexicon>> = {
  en: english, la: latin, fr: french, it: italian, es: spanish, de: german,
};

// Dictionary lookup

/**
 * Fold Latin vowel marks and ligatures for comparison with classical spellings.
 *
 * Args:
 *   text: Lowercase Latin text.
 *
 * Returns:
 *   Text with unmarked vowels and expanded ligatures.
 *
 * Examples:
 *   latinForm("rōsæ") // "rosae"
 */
export function latinForm(text: string): string {
  return text.normalize("NFD").replace(/[\u0304\u0306]/gu, "").normalize("NFC")
    .replaceAll("æ", "ae").replaceAll("œ", "oe");
}

function _inflected(
  word: string, rules: readonly Inflection[], has: (lemma: string) => boolean,
): boolean {
  return rules.some(([ending, lemmaEndings]) => {
    const match = ending.exec(word);
    if (!match || match.index < 2) return false;
    const stem = word.slice(0, match.index);
    return lemmaEndings.some((suffix) => has(stem + (suffix === "$1" ? match[1] : suffix)));
  });
}

/**
 * Check a lowercase word against a compact lexicon and its inflection rules.
 *
 * Args:
 *   lexicon: The language vocabulary and morphology.
 *   word: A normalized word.
 *   extra: Optional dictionary lookup for additional exact spellings and lemmas.
 *
 * Returns:
 *   Whether the word or a supported inflection is in the vocabulary.
 *
 * Examples:
 *   isLexiconWord(LEXICONS.la, "terram") // true
 *   isLexiconWord(LEXICONS.en, "harborkz") // false
 */
export function isLexiconWord(
  lexicon: Lexicon, word: string, extra: (lemma: string) => boolean = () => false,
): boolean {
  const lexicalForm = lexicon.code === "la" ? latinForm(word) : word;
  const has = (lemma: string): boolean => lexicon.functionWords.has(lemma) || lexicon.words.has(lemma) || extra(lemma);
  const hasLemma = lexicon.code === "de"
    ? (lemma: string): boolean => has(lemma) || has(lemma.replaceAll("ä", "a").replaceAll("ö", "o").replaceAll("ü", "u"))
    : has;
  const knows = (part: string): boolean => has(part) || _inflected(part, lexicon.inflections, hasLemma);
  if (knows(lexicalForm)) return true;
  if (lexicon.code === "la" && /(?:que|ve|ne)$/u.test(lexicalForm)) {
    return knows(lexicalForm.replace(/(?:que|ve|ne)$/u, ""));
  }
  const parts = lexicalForm.split(/[-']/u);
  return parts.length > 1 && parts.every((part, index) =>
    knows(part) || (index < parts.length - 1 && lexicon.elisions.has(part)));
}

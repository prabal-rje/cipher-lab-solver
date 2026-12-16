using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using CrypTool.Plugins.HomophonicSubstitutionAnalyzer;
using LanguageStatisticsLib;

namespace CrypToolHeadless
{
    internal static class Program
    {
        private const float Ct2NormalizeMax = 10_000_000f;
        private static readonly Encoding Utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);

        private static int Main(string[] args)
        {
            if (args.Length == 0 || args[0] == "-h" || args[0] == "--help")
            {
                PrintUsage();
                return 0;
            }

            try
            {
                string cmd = args[0].ToLowerInvariant();
                Dictionary<string, string> opts = ParseArgs(args.Skip(1).ToArray());

                switch (cmd)
                {
                    case "build-ngrams":
                        return RunBuildNgrams(opts);
                    case "solve":
                        return RunSolve(opts);
                    default:
                        Console.Error.WriteLine("Unknown command: " + cmd);
                        PrintUsage();
                        return 2;
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("ERROR: " + ex.Message);
                Console.Error.WriteLine(ex.StackTrace);
                return 1;
            }
        }

        private static void PrintUsage()
        {
            Console.WriteLine("ct2-hsa: Headless CrypTool 2 HomophonicSubstitutionAnalyzer (Kopal 2019/2023)");
            Console.WriteLine();
            Console.WriteLine("Commands:");
            Console.WriteLine("  build-ngrams --corpus <txt> --out-dir <dir> --lang <code> [--alphabet <chars>]");
            Console.WriteLine("               [--use-spaces] [--max-order 4|5] [--collapse-spaces]");
            Console.WriteLine();
            Console.WriteLine("  solve --cipher <file> --stats-dir <dir> --lang <code> [options]");
            Console.WriteLine("        --format separated|single|number-groups   (default: separated)");
            Console.WriteLine("        --separator <char>                        (default: ' ')");
            Console.WriteLine("        --ngram-order 3|4|5                       (default: 5)");
            Console.WriteLine("        --use-spaces                              (include space in plaintext alphabet)");
            Console.WriteLine("        --use-nulls                               (append '#' null symbol)");
            Console.WriteLine("        --null-max <int>                          (LetterLimits '#' upper seed; upstream HillClimber adds 2 buffer '#' slots; default: 2)");
            Console.WriteLine("        --steps <int>                             (SA steps per restart; default: 200000)");
            Console.WriteLine("        --restarts <int>                          (number of restarts; default: 10)");
            Console.WriteLine("        --start-temp <double>                     (start temperature; default: 15000)");
            Console.WriteLine("        --key-dist language|uniform               (default: language)");
            Console.WriteLine("        --homophonicity <int>                     (used if --key-dist uniform; default: 2)");
            Console.WriteLine("        --unigrams-json <file>                    (optional custom unigram probs JSON)");
            Console.WriteLine("        --keylength-factor <double>               (default: 1.3, matching CT2 UI)");
            Console.WriteLine("        --threads <int>                           (parallel restart workers; default: 1)");
            Console.WriteLine("        --out-json <file>                         (write structured JSON result)");
        }

        private static Dictionary<string, string> ParseArgs(string[] args)
        {
            var dict = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                if (!a.StartsWith("--"))
                {
                    throw new ArgumentException("Unexpected positional argument: " + a);
                }
                string key = a.Substring(2);
                if (i + 1 < args.Length && !args[i + 1].StartsWith("--"))
                {
                    dict[key] = args[i + 1];
                    i++;
                }
                else
                {
                    dict[key] = "true";
                }
            }
            return dict;
        }

        private static string Require(Dictionary<string, string> opts, string key)
        {
            if (!opts.TryGetValue(key, out string val) || string.IsNullOrEmpty(val))
            {
                throw new ArgumentException("Missing required option --" + key);
            }
            return val;
        }

        private static string GetOrDefault(Dictionary<string, string> opts, string key, string fallback)
        {
            return opts.TryGetValue(key, out string val) ? val : fallback;
        }

        private static bool GetFlag(Dictionary<string, string> opts, string key)
        {
            return opts.TryGetValue(key, out string val) &&
                   !string.Equals(val, "false", StringComparison.OrdinalIgnoreCase);
        }

        private static int RunBuildNgrams(Dictionary<string, string> opts)
        {
            string corpusPath = Require(opts, "corpus");
            string outDir = Require(opts, "out-dir");
            string lang = Require(opts, "lang").ToLowerInvariant();
            bool useSpaces = GetFlag(opts, "use-spaces");
            bool collapseSpaces = GetFlag(opts, "collapse-spaces");
            int maxOrder = int.Parse(GetOrDefault(opts, "max-order", "5"), CultureInfo.InvariantCulture);

            if (maxOrder < 1 || maxOrder > 5)
            {
                throw new ArgumentException("--max-order must be between 1 and 5.");
            }

            string alphabet;
            if (opts.TryGetValue("alphabet", out string customAlpha) && !string.IsNullOrEmpty(customAlpha))
            {
                alphabet = customAlpha.ToUpperInvariant();
            }
            else if (LanguageStatistics.Alphabets.TryGetValue(lang, out string builtInAlpha))
            {
                alphabet = builtInAlpha;
            }
            else
            {
                alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
            }

            if (useSpaces)
            {
                if (!alphabet.Contains(" "))
                {
                    alphabet += " ";
                }
            }
            else
            {
                alphabet = alphabet.Replace(" ", "");
            }

            if (alphabet.Distinct().Count() != alphabet.Length)
            {
                throw new ArgumentException("Alphabet contains duplicate characters: " + alphabet);
            }

            Directory.CreateDirectory(outDir);

            int alphaLen = alphabet.Length;
            var charToIdx = new Dictionary<char, int>(alphaLen);
            for (int i = 0; i < alphaLen; i++)
            {
                charToIdx[alphabet[i]] = i;
            }

            long[] counts = new long[maxOrder];
            uint[][] flatFreqs = new uint[maxOrder][];
            long stride = 1;
            for (int n = 1; n <= maxOrder; n++)
            {
                stride *= alphaLen;
                if (stride > int.MaxValue / 4)
                {
                    throw new InvalidOperationException(
                        string.Format("Order {0} with alphabet length {1} exceeds dense array limit ({2} cells).", n, alphaLen, stride));
                }
                flatFreqs[n - 1] = new uint[stride];
            }

            int[] ring = new int[maxOrder];
            long validChars = 0;
            bool prevWasSpace = false;

            var sw = Stopwatch.StartNew();
            using (var reader = new StreamReader(corpusPath, Encoding.UTF8))
            {
                int raw;
                while ((raw = reader.Read()) != -1)
                {
                    char c = char.ToUpperInvariant((char)raw);
                    if (c == '\r' || c == '\n' || c == '\t')
                    {
                        c = ' ';
                    }
                    if (!charToIdx.TryGetValue(c, out int idx))
                    {
                        continue;
                    }
                    if (useSpaces && collapseSpaces && c == ' ')
                    {
                        if (prevWasSpace)
                        {
                            continue;
                        }
                        prevWasSpace = true;
                    }
                    else
                    {
                        prevWasSpace = false;
                    }

                    validChars++;
                    for (int k = 0; k < maxOrder - 1; k++)
                    {
                        ring[k] = ring[k + 1];
                    }
                    ring[maxOrder - 1] = idx;

                    for (int n = 1; n <= maxOrder; n++)
                    {
                        if (validChars >= n)
                        {
                            long flatIdx = 0;
                            for (int p = maxOrder - n; p < maxOrder; p++)
                            {
                                flatIdx = flatIdx * alphaLen + ring[p];
                            }
                            flatFreqs[n - 1][flatIdx]++;
                            counts[n - 1]++;
                        }
                    }
                }
            }

            if (validChars < maxOrder)
            {
                throw new InvalidOperationException("Corpus has fewer valid characters than --max-order.");
            }

            string suffix = useSpaces ? "-sp" : "";
            for (int n = 1; n <= maxOrder; n++)
            {
                string outFile = Path.Combine(outDir, string.Format("{0}-{1}gram-nocs{2}.gz", lang, n, suffix));
                ulong sum = (ulong)counts[n - 1];
                uint[] arr = flatFreqs[n - 1];
                WriteCtlsFile(outFile, lang, n, alphabet, arr, sum);
                Console.WriteLine("Wrote {0} ({1} {2}-grams counted, {3} dense cells)", outFile, sum, n, arr.Length);
            }

            var unigramMap = new Dictionary<string, double>(alphaLen);
            double totalUni = counts[0];
            for (int i = 0; i < alphaLen; i++)
            {
                unigramMap[alphabet[i].ToString()] = flatFreqs[0][i] / totalUni;
            }
            string uniPath = Path.Combine(outDir, string.Format("{0}-unigrams{1}.json", lang, suffix));
            File.WriteAllText(uniPath, JsonSerializer.Serialize(new
            {
                lang,
                alphabet,
                use_spaces = useSpaces,
                valid_chars = validChars,
                unigrams = unigramMap
            }, new JsonSerializerOptions { WriteIndented = true }), Utf8NoBom);

            sw.Stop();
            Console.WriteLine("Built CTLS n-grams in {0:F2}s ({1} valid characters).", sw.Elapsed.TotalSeconds, validChars);
            return 0;
        }

        private static void WriteCtlsFile(string outputPath, string langCode, int gramLength, string alphabet, uint[] flatCounts, ulong sum)
        {
            using (var fs = new FileStream(outputPath, FileMode.Create, FileAccess.Write))
            using (var gz = new GZipStream(fs, CompressionLevel.Optimal))
            using (var bw = new BinaryWriter(gz, Utf8NoBom))
            {
                bw.Write(LanguageStatisticsFile.FileFormatMagicNumber);
                bw.Write(langCode);
                bw.Write(gramLength);
                bw.Write(alphabet);

                float floorVal = (float)Math.Log(1.0 / sum);
                double denom = (double)sum;
                for (int i = 0; i < flatCounts.Length; i++)
                {
                    uint c = flatCounts[i];
                    float logp = c == 0 ? floorVal : (float)Math.Log(c / denom);
                    bw.Write(logp);
                }
            }
        }

        private static int RunSolve(Dictionary<string, string> opts)
        {
            string cipherPath = Require(opts, "cipher");
            string statsDir = Require(opts, "stats-dir");
            string lang = Require(opts, "lang").ToLowerInvariant();

            string formatStr = GetOrDefault(opts, "format", "separated").ToLowerInvariant();
            string sepStr = GetOrDefault(opts, "separator", " ");
            char separator = sepStr.Length > 0 ? sepStr[0] : ' ';
            int ngramOrder = int.Parse(GetOrDefault(opts, "ngram-order", "5"), CultureInfo.InvariantCulture);
            bool useSpaces = GetFlag(opts, "use-spaces");
            bool useNulls = GetFlag(opts, "use-nulls");
            int steps = int.Parse(GetOrDefault(opts, "steps", "200000"), CultureInfo.InvariantCulture);
            int restarts = int.Parse(GetOrDefault(opts, "restarts", "10"), CultureInfo.InvariantCulture);
            double startTemp = double.Parse(GetOrDefault(opts, "start-temp", "15000"), CultureInfo.InvariantCulture);
            string keyDist = GetOrDefault(opts, "key-dist", "language").ToLowerInvariant();
            int homophonicity = int.Parse(GetOrDefault(opts, "homophonicity", "2"), CultureInfo.InvariantCulture);
            int nullMax = Math.Max(1, int.Parse(GetOrDefault(opts, "null-max", "2"), CultureInfo.InvariantCulture));
            double keylengthFactor = double.Parse(GetOrDefault(opts, "keylength-factor", "1.3"), CultureInfo.InvariantCulture);
            int threads = Math.Max(1, int.Parse(GetOrDefault(opts, "threads", "1"), CultureInfo.InvariantCulture));
            string unigramsJsonPath = GetOrDefault(opts, "unigrams-json", "");
            string outJsonPath = GetOrDefault(opts, "out-json", "");

            Grams grams = LoadAndNormalizeGrams(lang, statsDir, ngramOrder, useSpaces);
            string plainAlphabet = grams.Alphabet;
            if (useNulls)
            {
                plainAlphabet += "#";
            }

            string rawCipher = File.ReadAllText(cipherPath, Encoding.UTF8).Trim();
            List<string> cipherTokens = TokenizeCiphertext(rawCipher, formatStr, separator);
            if (cipherTokens.Count == 0)
            {
                throw new InvalidOperationException("Ciphertext produced zero tokens.");
            }

            var tokenToId = new Dictionary<string, int>(StringComparer.Ordinal);
            var idToToken = new List<string>();
            int[] consecutiveIds = new int[cipherTokens.Count];
            for (int i = 0; i < cipherTokens.Count; i++)
            {
                string tok = cipherTokens[i];
                if (!tokenToId.TryGetValue(tok, out int id))
                {
                    id = idToToken.Count;
                    tokenToId[tok] = id;
                    idToToken.Add(tok);
                }
                consecutiveIds[i] = id;
            }

            int distinctSymbols = idToToken.Count;
            int keylength = Math.Max(Math.Max(5, distinctSymbols + 3), (int)Math.Ceiling(distinctSymbols * keylengthFactor));

            var cipherAlphabetBuilder = new StringBuilder(Math.Max(1000, keylength + 10));
            for (int i = 41; i < 41 + Math.Max(1000, keylength + 10); i++)
            {
                cipherAlphabetBuilder.Append((char)i);
            }
            string cipherAlphabet = cipherAlphabetBuilder.ToString();

            List<LetterLimits> letterLimits = BuildLetterLimits(lang, plainAlphabet, useSpaces, useNulls, nullMax, keyDist, homophonicity, unigramsJsonPath);

            Console.WriteLine("Loaded {0}-grams for '{1}' (alphabet='{2}', |A|={3}, useSpaces={4}).",
                grams.GramSize(), lang, plainAlphabet, plainAlphabet.Length, useSpaces);
            Console.WriteLine("Ciphertext: {0} tokens, {1} distinct symbols, keylength={2}, steps={3}, restarts={4}, T0={5}, threads={6}",
                cipherTokens.Count, distinctSymbols, keylength, steps, restarts, startTemp, threads);

            object bestLock = new object();
            double overallBestCost = double.MinValue;
            string overallBestPlaintext = "";
            string overallBestKeyString = "";
            int overallBestRestart = -1;
            int completedRestarts = 0;

            var sw = Stopwatch.StartNew();
            Parallel.For(0, restarts, new ParallelOptions { MaxDegreeOfParallelism = threads }, restartIdx =>
            {
                Text cipherText = new Text(consecutiveIds);
                var cfg = new AnalyzerConfiguration(keylength, cipherText)
                {
                    PlaintextMapping = plainAlphabet,
                    PlaintextAlphabet = plainAlphabet,
                    CiphertextAlphabet = cipherAlphabet,
                    Steps = steps,
                    Restarts = 1,
                    StartTemperature = startTemp,
                    Separator = separator,
                    UseNulls = useNulls,
                    AnalysisMode = AnalysisMode.FullAutomatic,
                    KeyLetterLimits = letterLimits.Select(l => new LetterLimits
                    {
                        Letter = l.Letter,
                        MinValue = l.MinValue,
                        MaxValue = l.MaxValue
                    }).ToList()
                };

                var hc = new HillClimber(cfg) { Grams = grams };
                double localBestCost = double.MinValue;
                string localBestPlain = "";
                string localBestKey = "";

                hc.NewBestValue += (sender, ev) =>
                {
                    if (ev.CostValue > localBestCost)
                    {
                        localBestCost = ev.CostValue;
                        localBestPlain = ev.Plaintext;
                        localBestKey = ev.PlaintextMapping;
                    }
                };

                hc.Execute();

                int done = Interlocked.Increment(ref completedRestarts);
                lock (bestLock)
                {
                    if (localBestCost > overallBestCost)
                    {
                        overallBestCost = localBestCost;
                        overallBestPlaintext = localBestPlain;
                        overallBestKeyString = localBestKey;
                        overallBestRestart = restartIdx;
                    }
                    Console.WriteLine("[restart {0}/{1}] local_cost={2:F2} overall_best={3:F2} elapsed={4:F2}s",
                        done, restarts, localBestCost, overallBestCost, sw.Elapsed.TotalSeconds);
                }
            });
            sw.Stop();

            double totalSteps = (double)steps * restarts;
            double stepsPerSec = totalSteps / Math.Max(1e-6, sw.Elapsed.TotalSeconds);

            var symbolMapping = new Dictionary<string, string>(distinctSymbols);
            for (int id = 0; id < distinctSymbols; id++)
            {
                symbolMapping[idToToken[id]] = id < overallBestKeyString.Length
                    ? overallBestKeyString[id].ToString()
                    : "?";
            }

            Console.WriteLine();
            Console.WriteLine("=== BEST RESULT ===");
            Console.WriteLine("Cost:      {0:F2} (restart {1})", overallBestCost, overallBestRestart);
            Console.WriteLine("Elapsed:   {0:F3}s ({1:F0} SA steps/s across {2} thread(s))", sw.Elapsed.TotalSeconds, stepsPerSec, threads);
            Console.WriteLine("Plaintext: {0}", overallBestPlaintext);

            if (!string.IsNullOrEmpty(outJsonPath))
            {
                var payload = new
                {
                    solver = "CrypTool2-HomophonicSubstitutionAnalyzer",
                    lang,
                    ngram_order = grams.GramSize(),
                    alphabet = plainAlphabet,
                    use_spaces = useSpaces,
                    use_nulls = useNulls,
                    null_max = nullMax,
                    key_dist = keyDist,
                    homophonicity,
                    cipher_length = cipherTokens.Count,
                    distinct_symbols = distinctSymbols,
                    keylength,
                    steps_per_restart = steps,
                    restarts,
                    start_temperature = startTemp,
                    threads,
                    elapsed_seconds = sw.Elapsed.TotalSeconds,
                    steps_per_second = stepsPerSec,
                    best_restart = overallBestRestart,
                    best_cost = overallBestCost,
                    key_string = overallBestKeyString,
                    letter_limits = letterLimits.Select(l => new
                    {
                        letter = (l.Letter >= 0 && l.Letter < plainAlphabet.Length)
                            ? plainAlphabet[l.Letter].ToString()
                            : "?",
                        min = l.MinValue,
                        max = l.MaxValue
                    }).ToList(),
                    plaintext = overallBestPlaintext,
                    mapping = symbolMapping
                };
                string dir = Path.GetDirectoryName(Path.GetFullPath(outJsonPath));
                if (!string.IsNullOrEmpty(dir))
                {
                    Directory.CreateDirectory(dir);
                }
                File.WriteAllText(outJsonPath, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }), Utf8NoBom);
                Console.WriteLine("Wrote JSON output to {0}", outJsonPath);
            }

            return 0;
        }

        private static Grams LoadAndNormalizeGrams(string lang, string statsDir, int order, bool useSpaces)
        {
            Grams grams;
            switch (order)
            {
                case 3:
                    grams = new Trigrams(lang, statsDir, useSpaces);
                    break;
                case 4:
                    grams = new Tetragrams(lang, statsDir, useSpaces);
                    break;
                case 5:
                    grams = new Pentagrams(lang, statsDir, useSpaces);
                    break;
                default:
                    throw new ArgumentException("--ngram-order must be 3, 4, or 5 (6-grams have an upstream CalculateCost(List<int>) bug in CT2 Hexagrams.cs).");
            }
            grams.Normalize(Ct2NormalizeMax);
            return grams;
        }

        private static List<string> TokenizeCiphertext(string rawCipher, string format, char separator)
        {
            string flat = rawCipher.Replace("\r\n", " ").Replace("\r", " ").Replace("\n", " ");
            var tokens = new List<string>();
            switch (format)
            {
                case "single":
                    foreach (char c in rawCipher.Replace("\r", "").Replace("\n", ""))
                    {
                        tokens.Add(c.ToString());
                    }
                    break;
                case "number-groups":
                    string digits = new string(rawCipher.Where(c => !char.IsWhiteSpace(c)).ToArray());
                    for (int i = 0; i + 1 < digits.Length; i += 2)
                    {
                        tokens.Add(digits.Substring(i, 2));
                    }
                    break;
                case "separated":
                default:
                    string[] parts = separator == ' '
                        ? flat.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries)
                        : flat.Split(new[] { separator }, StringSplitOptions.RemoveEmptyEntries);
                    foreach (string part in parts)
                    {
                        string trimmed = part.Trim();
                        if (trimmed.Length > 0)
                        {
                            tokens.Add(trimmed);
                        }
                    }
                    break;
            }
            return tokens;
        }

        private static List<LetterLimits> BuildLetterLimits(
            string lang,
            string plainAlphabet,
            bool useSpaces,
            bool useNulls,
            int nullMax,
            string keyDist,
            int homophonicity,
            string unigramsJsonPath)
        {
            var limits = new List<LetterLimits>();
            int coreLen = plainAlphabet.Length - (useNulls ? 1 : 0);
            int letterCount = coreLen - (useSpaces && plainAlphabet[coreLen - 1] == ' ' ? 1 : 0);

            if (keyDist == "uniform")
            {
                for (int i = 0; i < letterCount; i++)
                {
                    limits.Add(new LetterLimits { Letter = i, MinValue = homophonicity, MaxValue = homophonicity });
                }
            }
            else
            {
                double[] unigrams = null;
                if (!string.IsNullOrEmpty(unigramsJsonPath) && File.Exists(unigramsJsonPath))
                {
                    using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(unigramsJsonPath, Encoding.UTF8)))
                    {
                        JsonElement uniEl = doc.RootElement.GetProperty("unigrams");
                        unigrams = new double[letterCount];
                        for (int i = 0; i < letterCount; i++)
                        {
                            string ch = plainAlphabet[i].ToString();
                            unigrams[i] = uniEl.TryGetProperty(ch, out JsonElement p) ? p.GetDouble() : (1.0 / letterCount);
                        }
                    }
                }
                else if (LanguageStatistics.Unigrams.TryGetValue(lang, out double[] builtinUni))
                {
                    unigrams = builtinUni;
                }

                for (int i = 0; i < letterCount; i++)
                {
                    int minv = 1;
                    int maxv = 2;
                    if (unigrams != null && i < unigrams.Length)
                    {
                        minv = Math.Max(1, (int)Math.Ceiling(unigrams[i] * letterCount));
                        maxv = minv * 2;
                    }
                    limits.Add(new LetterLimits { Letter = i, MinValue = minv, MaxValue = maxv });
                }
            }

            if (useSpaces)
            {
                int spIdx = plainAlphabet.IndexOf(' ');
                if (spIdx >= 0)
                {
                    limits.Add(new LetterLimits { Letter = spIdx, MinValue = 2, MaxValue = 3 });
                }
            }
            if (useNulls)
            {
                int nullIdx = plainAlphabet.IndexOf('#');
                if (nullIdx >= 0)
                {
                    limits.Add(new LetterLimits { Letter = nullIdx, MinValue = 1, MaxValue = nullMax });
                }
            }
            return limits;
        }
    }
}

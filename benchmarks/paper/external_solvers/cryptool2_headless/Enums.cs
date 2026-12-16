// Minimal interoperability enum required by CrypTool 2's HillClimber.cs
// (AnalyzerConfiguration.AnalysisMode) without pulling in WPF or CrypTool.PluginBase.

namespace CrypTool.Plugins.HomophonicSubstitutionAnalyzer
{
    public enum AnalysisMode
    {
        SemiAutomatic,
        FullAutomatic
    }
}

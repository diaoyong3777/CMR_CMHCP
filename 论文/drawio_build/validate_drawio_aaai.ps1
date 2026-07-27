param(
    [Parameter(Position = 0)]
    [string]$DrawioPath = '',

    [Parameter(Position = 1)]
    [ValidateRange(0.1, 100.0)]
    [double]$FinalWidthInches = 6.975
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($DrawioPath)) {
    $DrawioPath = Join-Path (Split-Path -Parent $PSScriptRoot) '论文模型图.drawio'
}

# AAAI author kit: illustration text >= 9 pt, strokes >= 0.5 pt.
$MinimumFontPt = 9.0
$MinimumStrokePt = 0.5
$MinimumContrast = 4.5
$InvariantCulture = [System.Globalization.CultureInfo]::InvariantCulture

function Convert-ToDouble {
    param(
        [AllowNull()]
        [object]$Value,
        [double]$DefaultValue = 0.0
    )

    if ($null -eq $Value -or [string]::IsNullOrWhiteSpace([string]$Value)) {
        return $DefaultValue
    }

    return [double]::Parse([string]$Value, $InvariantCulture)
}

function ConvertFrom-DrawioStyle {
    param([AllowNull()][string]$Style)

    $result = @{}
    if ([string]::IsNullOrWhiteSpace($Style)) {
        return $result
    }

    foreach ($token in ($Style -split ';')) {
        $separator = $token.IndexOf('=')
        if ($separator -gt 0) {
            $key = $token.Substring(0, $separator).Trim()
            $value = $token.Substring($separator + 1).Trim()
            $result[$key] = $value
        }
    }

    return $result
}

function Get-PlainText {
    param([AllowNull()][string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return ''
    }

    $text = [System.Net.WebUtility]::HtmlDecode($Value)
    $text = [regex]::Replace($text, '(?i)<br\s*/?>', ' / ')
    $text = [regex]::Replace($text, '<[^>]+>', '')
    $text = [System.Net.WebUtility]::HtmlDecode($text)
    $text = [regex]::Replace($text, '\s+', ' ').Trim()
    return $text
}

function Get-ShortText {
    param(
        [AllowNull()][string]$Text,
        [int]$MaximumLength = 72
    )

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return '(no label)'
    }
    if ($Text.Length -le $MaximumLength) {
        return $Text
    }
    return $Text.Substring(0, $MaximumLength - 3) + '...'
}

function Test-AllowedFontFamily {
    param([AllowNull()][string]$FontFamily)

    if ([string]::IsNullOrWhiteSpace($FontFamily)) {
        return $false
    }

    $decoded = [System.Uri]::UnescapeDataString($FontFamily).Trim()
    return ($decoded -match '^(?i:Helvetica|Times)(?:\s|$)')
}

function Get-RgbColor {
    param([AllowNull()][string]$Color)

    if ([string]::IsNullOrWhiteSpace($Color) -or $Color -notmatch '^#([0-9A-Fa-f]{6})$') {
        return $null
    }

    $hex = $Matches[1]
    return [pscustomobject]@{
        R = [Convert]::ToInt32($hex.Substring(0, 2), 16)
        G = [Convert]::ToInt32($hex.Substring(2, 2), 16)
        B = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    }
}

function Get-LinearChannel {
    param([int]$Channel)

    $normalized = $Channel / 255.0
    if ($normalized -le 0.04045) {
        return $normalized / 12.92
    }
    return [Math]::Pow((($normalized + 0.055) / 1.055), 2.4)
}

function Get-WhiteContrastRatio {
    param([string]$Color)

    $rgb = Get-RgbColor -Color $Color
    if ($null -eq $rgb) {
        return $null
    }

    $luminance = (0.2126 * (Get-LinearChannel $rgb.R)) +
                 (0.7152 * (Get-LinearChannel $rgb.G)) +
                 (0.0722 * (Get-LinearChannel $rgb.B))
    return 1.05 / ($luminance + 0.05)
}

function Test-IsWhiteBackground {
    param([hashtable]$StyleMap)

    if (-not $StyleMap.ContainsKey('fillColor')) {
        return $true
    }

    $fill = [string]$StyleMap['fillColor']
    return ([string]::IsNullOrWhiteSpace($fill) -or
            $fill -eq 'none' -or
            $fill -eq '#FFFFFF' -or
            $fill -eq '#ffffff' -or
            $fill -eq 'white')
}

function Write-SectionTitle {
    param([string]$Title)

    Write-Host ''
    Write-Host ('=== {0} ===' -f $Title)
}

$resolvedPath = (Resolve-Path -LiteralPath $DrawioPath).Path
$xmlText = Get-Content -LiteralPath $resolvedPath -Raw -Encoding UTF8
[xml]$document = $xmlText

$diagram = @($document.mxfile.diagram)[0]
if ($null -eq $diagram -or $null -eq $diagram.mxGraphModel) {
    throw 'The validator requires an uncompressed Draw.io XML file (mxGraphModel was not found).'
}

$graph = $diagram.mxGraphModel
$cells = @($graph.root.mxCell)
$cellById = @{}
foreach ($cell in $cells) {
    $cellId = $cell.GetAttribute('id')
    if (-not [string]::IsNullOrWhiteSpace($cellId)) {
        $cellById[$cellId] = $cell
    }
}

# Skip the reference layer itself and every descendant of that layer.
function Test-IsReferenceCell {
    param([System.Xml.XmlElement]$Cell)

    $current = $Cell
    $visited = @{}
    while ($null -ne $current) {
        $currentId = $current.GetAttribute('id')
        if ($currentId -eq 'reference-layer') {
            return $true
        }
        if ([string]::IsNullOrWhiteSpace($currentId) -or $visited.ContainsKey($currentId)) {
            break
        }
        $visited[$currentId] = $true

        $parentId = $current.GetAttribute('parent')
        if ([string]::IsNullOrWhiteSpace($parentId) -or -not $cellById.ContainsKey($parentId)) {
            break
        }
        $current = $cellById[$parentId]
    }
    return $false
}

function Test-IsHiddenCell {
    param([System.Xml.XmlElement]$Cell)

    $current = $Cell
    $visited = @{}
    while ($null -ne $current) {
        if ($current.GetAttribute('visible') -eq '0') {
            return $true
        }

        $currentId = $current.GetAttribute('id')
        if ([string]::IsNullOrWhiteSpace($currentId) -or $visited.ContainsKey($currentId)) {
            break
        }
        $visited[$currentId] = $true

        $parentId = $current.GetAttribute('parent')
        if ([string]::IsNullOrWhiteSpace($parentId) -or -not $cellById.ContainsKey($parentId)) {
            break
        }
        $current = $cellById[$parentId]
    }
    return $false
}

$mainCells = @($cells | Where-Object {
    -not (Test-IsReferenceCell -Cell $_) -and -not (Test-IsHiddenCell -Cell $_)
})

# Child vertex positions are relative to their parent group, so add ancestor offsets.
$absoluteXCache = @{}
function Get-AbsoluteX {
    param([System.Xml.XmlElement]$Cell)

    $id = $Cell.GetAttribute('id')
    if (-not [string]::IsNullOrWhiteSpace($id) -and $absoluteXCache.ContainsKey($id)) {
        return [double]$absoluteXCache[$id]
    }

    $x = 0.0
    $geometry = $Cell.SelectSingleNode('mxGeometry')
    if ($null -ne $geometry) {
        $x = Convert-ToDouble -Value $geometry.GetAttribute('x') -DefaultValue 0.0
    }

    $parentId = $Cell.GetAttribute('parent')
    if (-not [string]::IsNullOrWhiteSpace($parentId) -and $cellById.ContainsKey($parentId)) {
        $parentCell = $cellById[$parentId]
        if ($parentCell.GetAttribute('vertex') -eq '1') {
            $x += Get-AbsoluteX -Cell $parentCell
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($id)) {
        $absoluteXCache[$id] = $x
    }
    return $x
}

$contentLeft = [double]::PositiveInfinity
$contentRight = [double]::NegativeInfinity
foreach ($cell in $mainCells) {
    $geometry = $cell.SelectSingleNode('mxGeometry')
    if ($cell.GetAttribute('vertex') -ne '1' -or $null -eq $geometry) {
        continue
    }

    $width = Convert-ToDouble -Value $geometry.GetAttribute('width') -DefaultValue 0.0
    if ($width -lt 0.0) {
        continue
    }
    $left = Get-AbsoluteX -Cell $cell
    $right = $left + $width
    if ($left -lt $contentLeft) { $contentLeft = $left }
    if ($right -gt $contentRight) { $contentRight = $right }
}

if ([double]::IsPositiveInfinity($contentLeft) -or [double]::IsNegativeInfinity($contentRight)) {
    throw 'No non-reference vertex geometry was found.'
}

$contentWidth = $contentRight - $contentLeft
$canvasWidth = Convert-ToDouble -Value $graph.GetAttribute('pageWidth') -DefaultValue $contentWidth
if ($canvasWidth -le 0.0) {
    throw 'Canvas width must be greater than zero.'
}

# Draw.io geometry/font/stroke values are CSS pixels; scaling the whole canvas gives this pt ratio.
$pointsPerDrawioUnit = ($FinalWidthInches * 72.0) / $canvasWidth
$contentWidthInches = ($contentWidth / $canvasWidth) * $FinalWidthInches

$textRecords = @()
$strokeRecords = @()
$contrastRecords = @()

foreach ($cell in $mainCells) {
    $style = $cell.GetAttribute('style')
    $styleMap = ConvertFrom-DrawioStyle -Style $style
    $plainText = Get-PlainText -Value $cell.GetAttribute('value')

    if (-not [string]::IsNullOrWhiteSpace($plainText)) {
        $fontSizeExplicit = $styleMap.ContainsKey('fontSize')
        $rawFontSize = 12.0
        if ($fontSizeExplicit) {
            $rawFontSize = Convert-ToDouble -Value $styleMap['fontSize'] -DefaultValue 12.0
        }

        $fontFamilyExplicit = $styleMap.ContainsKey('fontFamily')
        $fontFamily = ''
        if ($fontFamilyExplicit) {
            $fontFamily = [System.Uri]::UnescapeDataString([string]$styleMap['fontFamily'])
        }

        $fontColor = '#000000'
        if ($styleMap.ContainsKey('fontColor')) {
            $fontColor = [string]$styleMap['fontColor']
        }

        $textRecord = [pscustomobject]@{
            Id = $cell.GetAttribute('id')
            Text = $plainText
            RawSize = $rawFontSize
            FinalPt = $rawFontSize * $pointsPerDrawioUnit
            SizeExplicit = $fontSizeExplicit
            FontFamily = $fontFamily
            FamilyExplicit = $fontFamilyExplicit
            FamilyAllowed = (Test-AllowedFontFamily -FontFamily $fontFamily)
            FontColor = $fontColor
        }
        $textRecords += $textRecord

        if ((Test-IsWhiteBackground -StyleMap $styleMap) -and $null -ne (Get-RgbColor -Color $fontColor)) {
            $contrastRecords += [pscustomobject]@{
                Kind = 'fontColor'
                Color = $fontColor.ToUpperInvariant()
                CellId = $cell.GetAttribute('id')
                Text = $plainText
                Ratio = Get-WhiteContrastRatio -Color $fontColor
            }
        }
    }

    $strokeColor = ''
    $hasVisibleStroke = $false
    if ($styleMap.ContainsKey('strokeColor')) {
        $strokeColor = [string]$styleMap['strokeColor']
        $hasVisibleStroke = (-not [string]::IsNullOrWhiteSpace($strokeColor) -and $strokeColor -ne 'none')
    }
    elseif ($cell.GetAttribute('edge') -eq '1') {
        $strokeColor = '#000000'
        $hasVisibleStroke = $true
    }
    elseif ($cell.GetAttribute('vertex') -eq '1' -and $style -notmatch '(^|;)text(;|$)' -and $style -notmatch 'shape=image') {
        $strokeColor = '#000000'
        $hasVisibleStroke = $true
    }

    if ($styleMap.ContainsKey('strokeOpacity') -and (Convert-ToDouble -Value $styleMap['strokeOpacity']) -le 0.0) {
        $hasVisibleStroke = $false
    }

    if ($hasVisibleStroke) {
        $strokeWidthExplicit = $styleMap.ContainsKey('strokeWidth')
        $rawStrokeWidth = 1.0
        if ($strokeWidthExplicit) {
            $rawStrokeWidth = Convert-ToDouble -Value $styleMap['strokeWidth'] -DefaultValue 1.0
        }

        $strokeRecords += [pscustomobject]@{
            Id = $cell.GetAttribute('id')
            Text = $plainText
            RawWidth = $rawStrokeWidth
            FinalPt = $rawStrokeWidth * $pointsPerDrawioUnit
            WidthExplicit = $strokeWidthExplicit
            StrokeColor = $strokeColor
        }

        # White separator outlines around filled markers are not colors drawn on white.
        if ($strokeColor -notmatch '^(?i:#FFFFFF)$' -and $null -ne (Get-RgbColor -Color $strokeColor)) {
            $contrastRecords += [pscustomobject]@{
                Kind = 'strokeColor'
                Color = $strokeColor.ToUpperInvariant()
                CellId = $cell.GetAttribute('id')
                Text = $plainText
                Ratio = Get-WhiteContrastRatio -Color $strokeColor
            }
        }
    }
}

$fontFailures = @($textRecords | Where-Object { $_.FinalPt -lt $MinimumFontPt })
$strokeFailures = @($strokeRecords | Where-Object { $_.FinalPt -lt $MinimumStrokePt })
$familyFailures = @($textRecords | Where-Object { -not $_.FamilyAllowed })
$contrastFailures = @($contrastRecords | Where-Object { $_.Ratio -lt $MinimumContrast })

Write-Host 'AAAI Draw.io read-only validator'
Write-Host ('File                 : {0}' -f $resolvedPath)
Write-Host ('Final figure width   : {0:N3} in' -f $FinalWidthInches)
Write-Host ('Canvas width         : {0:N3} Draw.io units' -f $canvasWidth)
Write-Host ('Content x-range      : {0:N3} .. {1:N3}' -f $contentLeft, $contentRight)
Write-Host ('Content width        : {0:N3} units ({1:N3} in at the specified canvas width)' -f $contentWidth, $contentWidthInches)
Write-Host ('Scale conversion     : 1 Draw.io unit = {0:N4} pt' -f $pointsPerDrawioUnit)
Write-Host ('Checked cells        : {0} visible non-reference cells' -f $mainCells.Count)

Write-SectionTitle -Title 'Font size conversion'
Write-Host ('{0,10} {1,8} {2,12} {3,10}' -f 'Raw px', 'Count', 'Final pt', 'Result')
foreach ($group in ($textRecords | Group-Object -Property RawSize | Sort-Object { [double]$_.Name })) {
    $raw = [double]$group.Name
    $final = $raw * $pointsPerDrawioUnit
    $result = if ($final -ge $MinimumFontPt) { 'PASS' } else { 'FAIL' }
    Write-Host ('{0,10:N2} {1,8} {2,12:N3} {3,10}' -f $raw, $group.Count, $final, $result)
}

Write-SectionTitle -Title 'Stroke width conversion'
Write-Host ('{0,10} {1,8} {2,12} {3,10}' -f 'Raw px', 'Count', 'Final pt', 'Result')
foreach ($group in ($strokeRecords | Group-Object -Property RawWidth | Sort-Object { [double]$_.Name })) {
    $raw = [double]$group.Name
    $final = $raw * $pointsPerDrawioUnit
    $result = if ($final -ge $MinimumStrokePt) { 'PASS' } else { 'FAIL' }
    Write-Host ('{0,10:N2} {1,8} {2,12:N3} {3,10}' -f $raw, $group.Count, $final, $result)
}

Write-SectionTitle -Title ('Text below {0:N1} pt ({1})' -f $MinimumFontPt, $fontFailures.Count)
foreach ($item in ($fontFailures | Sort-Object FinalPt, Id)) {
    $explicit = if ($item.SizeExplicit) { '' } else { ' [default size]' }
    Write-Host ('[{0}] {1:N2}px -> {2:N3}pt{3}; {4}' -f $item.Id, $item.RawSize, $item.FinalPt, $explicit, (Get-ShortText $item.Text))
}
if ($fontFailures.Count -eq 0) { Write-Host 'None.' }

Write-SectionTitle -Title ('Strokes below {0:N1} pt ({1})' -f $MinimumStrokePt, $strokeFailures.Count)
foreach ($item in ($strokeFailures | Sort-Object FinalPt, Id)) {
    $explicit = if ($item.WidthExplicit) { '' } else { ' [default width]' }
    Write-Host ('[{0}] {1:N2}px -> {2:N3}pt{3}; {4}; {5}' -f $item.Id, $item.RawWidth, $item.FinalPt, $explicit, $item.StrokeColor, (Get-ShortText $item.Text))
}
if ($strokeFailures.Count -eq 0) { Write-Host 'None.' }

Write-SectionTitle -Title 'Font families (Helvetica/Times required)'
Write-Host ('{0,-28} {1,8} {2,10}' -f 'Family', 'Count', 'Result')
foreach ($group in ($textRecords | Group-Object -Property FontFamily | Sort-Object Name)) {
    $familyName = [string]$group.Name
    if ([string]::IsNullOrWhiteSpace($familyName)) { $familyName = '(not explicit)' }
    $result = if (Test-AllowedFontFamily -FontFamily ([string]$group.Name)) { 'PASS' } else { 'FAIL' }
    Write-Host ('{0,-28} {1,8} {2,10}' -f $familyName, $group.Count, $result)
}

if ($familyFailures.Count -gt 0) {
    Write-Host ''
    Write-Host ('Non-compliant font-family cells ({0}):' -f $familyFailures.Count)
    foreach ($item in ($familyFailures | Sort-Object FontFamily, Id)) {
        $familyName = $item.FontFamily
        if ([string]::IsNullOrWhiteSpace($familyName)) { $familyName = '(not explicit)' }
        Write-Host ('[{0}] {1}; {2}' -f $item.Id, $familyName, (Get-ShortText $item.Text))
    }
}

Write-SectionTitle -Title ('Explicit color contrast against white (minimum {0:N1}:1)' -f $MinimumContrast)
Write-Host ('{0,-13} {1,-10} {2,8} {3,10} {4,10}' -f 'Property', 'Color', 'Count', 'Ratio', 'Result')
foreach ($group in ($contrastRecords | Group-Object -Property Kind, Color | Sort-Object Name)) {
    $sample = @($group.Group)[0]
    $ratio = [double]$sample.Ratio
    $result = if ($ratio -ge $MinimumContrast) { 'PASS' } else { 'FAIL' }
    Write-Host ('{0,-13} {1,-10} {2,8} {3,10:N2} {4,10}' -f $sample.Kind, $sample.Color, $group.Count, $ratio, $result)
}

if ($contrastFailures.Count -gt 0) {
    Write-Host ''
    Write-Host ('Low-contrast cells ({0}):' -f $contrastFailures.Count)
    foreach ($item in ($contrastFailures | Sort-Object Ratio, Kind, Color, CellId)) {
        Write-Host ('[{0}] {1} {2}, {3:N2}:1; {4}' -f $item.CellId, $item.Kind, $item.Color, $item.Ratio, (Get-ShortText $item.Text))
    }
}

Write-SectionTitle -Title 'Summary'
Write-Host ('Text size failures      : {0}' -f $fontFailures.Count)
Write-Host ('Stroke width failures   : {0}' -f $strokeFailures.Count)
Write-Host ('Font family failures    : {0}' -f $familyFailures.Count)
Write-Host ('White contrast failures : {0}' -f $contrastFailures.Count)

$failureCount = $fontFailures.Count + $strokeFailures.Count + $familyFailures.Count + $contrastFailures.Count
if ($failureCount -gt 0) {
    Write-Host 'AAAI figure validation: FAIL'
    exit 2
}

Write-Host 'AAAI figure validation: PASS'
exit 0

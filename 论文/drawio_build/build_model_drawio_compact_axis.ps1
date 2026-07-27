param(
    [string]$OutputPath = '',
    [string]$InputImagePath = ''
)

$ErrorActionPreference = 'Stop'

# Keep the script ASCII-compatible so Windows PowerShell 5 can parse it reliably.
if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $fileName = -join @([char]0x8BBA, [char]0x6587, [char]0x6A21, [char]0x578B, [char]0x56FE)
    $OutputPath = Join-Path (Split-Path -Parent $PSScriptRoot) ($fileName + '.drawio')
}
if ([string]::IsNullOrWhiteSpace($InputImagePath)) {
    $InputImagePath = Join-Path $PSScriptRoot 'model_input.png'
}

$script:nextId = 2
$script:cells = New-Object System.Collections.Generic.List[string]

function Escape-Xml([string]$text) {
    return [Security.SecurityElement]::Escape($text)
}

function New-Id {
    $id = $script:nextId
    $script:nextId++
    return [string]$id
}

function Add-Vertex {
    param(
        [string]$Value,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Style,
        [string]$Parent = '1'
    )
    $id = New-Id
    $valueXml = Escape-Xml $Value
    $script:cells.Add("<mxCell id=`"$id`" value=`"$valueXml`" style=`"$Style`" vertex=`"1`" parent=`"$Parent`"><mxGeometry x=`"$X`" y=`"$Y`" width=`"$W`" height=`"$H`" as=`"geometry`"/></mxCell>")
    return $id
}

function Add-Edge {
    param(
        [string]$Source, [string]$Target,
        [string]$Style,
        [string]$Value = '',
        [string]$Parent = '1'
    )
    $id = New-Id
    $valueXml = Escape-Xml $Value
    $script:cells.Add("<mxCell id=`"$id`" value=`"$valueXml`" style=`"$Style`" edge=`"1`" parent=`"$Parent`" source=`"$Source`" target=`"$Target`"><mxGeometry relative=`"1`" as=`"geometry`"/></mxCell>")
    return $id
}

function Add-FreeEdge {
    param(
        [double]$X1, [double]$Y1, [double]$X2, [double]$Y2,
        [string]$Style,
        [string]$Value = ''
    )
    $id = New-Id
    $valueXml = Escape-Xml $Value
    $script:cells.Add("<mxCell id=`"$id`" value=`"$valueXml`" style=`"$Style`" edge=`"1`" parent=`"1`"><mxGeometry relative=`"1`" as=`"geometry`"><mxPoint x=`"$X1`" y=`"$Y1`" as=`"sourcePoint`"/><mxPoint x=`"$X2`" y=`"$Y2`" as=`"targetPoint`"/></mxGeometry></mxCell>")
    return $id
}

function Add-Text {
    param(
        [string]$Text,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [double]$Size = 31,
        [string]$Color = '#202124',
        [bool]$Bold = $false,
        [string]$Align = 'center',
        [string]$Font = 'Helvetica'
    )
    $fontStyle = if ($Bold) { 1 } else { 0 }
    return Add-Vertex $Text $X $Y $W $H "text;html=1;strokeColor=none;fillColor=none;align=$Align;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontFamily=$Font;fontSize=$Size;fontColor=$Color;fontStyle=$fontStyle;spacing=0;"
}

function Add-MathText {
    param(
        [string]$Latex,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [double]$Size = 31,
        [string]$Color = '#202124',
        [bool]$Display = $false,
        [string]$Align = 'center'
    )
    $value = if ($Display) { '$$' + $Latex + '$$' } else { '\(' + $Latex + '\)' }
    return Add-Vertex $value $X $Y $W $H "text;html=1;strokeColor=none;fillColor=none;align=$Align;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontFamily=Helvetica;fontSize=$Size;fontColor=$Color;spacing=0;"
}

function Add-Module {
    param(
        [string]$Text,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Stroke,
        [double]$Size = 31,
        [string]$Fill = '#FFFFFF'
    )
    return Add-Vertex $Text $X $Y $W $H "rounded=1;whiteSpace=wrap;html=1;arcSize=8;strokeColor=$Stroke;strokeWidth=2;fillColor=$Fill;fontFamily=Helvetica;fontSize=$Size;fontColor=#202124;align=center;verticalAlign=middle;spacing=4;"
}

function Add-Vector {
    param(
        [string[]]$Values,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Stroke,
        [double]$Size = 31,
        [bool]$Binary = $false
    )
    $ids = @()
    $cellW = $W / $Values.Count
    for ($i = 0; $i -lt $Values.Count; $i++) {
        $fill = '#FFFFFF'
        $fontColor = '#202124'
        if ($Binary -and $Values[$i] -eq '1') {
            $fill = '#111111'
            $fontColor = '#FFFFFF'
        }
        $ids += Add-Vertex $Values[$i] ($X + $i * $cellW) $Y $cellW $H "whiteSpace=wrap;html=1;rounded=0;strokeColor=$Stroke;strokeWidth=1.8;fillColor=$fill;fontFamily=Helvetica;fontSize=$Size;fontColor=$fontColor;align=center;verticalAlign=middle;spacing=0;"
    }
    return $ids
}

function Add-Dot {
    param(
        [double]$X, [double]$Y, [double]$D,
        [string]$Fill,
        [string]$Stroke = '#FFFFFF',
        [double]$Line = 1.8
    )
    return Add-Vertex '' $X $Y $D $D "ellipse;whiteSpace=wrap;html=1;aspect=fixed;strokeColor=$Stroke;strokeWidth=$Line;fillColor=$Fill;"
}

function Add-ImageShape {
    param(
        [string]$Path,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Stroke
    )
    # The image is hosted beside the local preview renderer. Keeping a relative
    # source avoids oversized remote export requests while remaining editable.
    $source = 'model_input.png'
    return Add-Vertex '' $X $Y $W $H "shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=0;aspect=fixed;image=$source;strokeColor=$Stroke;strokeWidth=2;rounded=1;arcSize=6;"
}

function Add-HashSpace {
    param(
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$CubeColor,
        [string]$AnchorColor,
        [string]$PositiveColor,
        [string]$HardColor,
        [string]$NegativeColor
    )
    $dx = $W * 0.17
    $dy = $H * 0.14
    $front = @(
        @(($X + $W * .05), ($Y + $H * .25)),
        @(($X + $W * .68), ($Y + $H * .25)),
        @(($X + $W * .68), ($Y + $H * .78)),
        @(($X + $W * .05), ($Y + $H * .78))
    )
    $back = @()
    foreach ($p in $front) { $back += ,@(($p[0] + $dx), ($p[1] - $dy)) }
    for ($i = 0; $i -lt 4; $i++) {
        $j = ($i + 1) % 4
        Add-FreeEdge $front[$i][0] $front[$i][1] $front[$j][0] $front[$j][1] "edgeStyle=none;html=1;strokeColor=$CubeColor;strokeWidth=2;endArrow=none;" | Out-Null
        Add-FreeEdge $back[$i][0] $back[$i][1] $back[$j][0] $back[$j][1] "edgeStyle=none;html=1;strokeColor=$CubeColor;strokeWidth=2;endArrow=none;" | Out-Null
        $dash = if ($i -eq 3) { 'dashed=1;dashPattern=4 4;' } else { '' }
        Add-FreeEdge $front[$i][0] $front[$i][1] $back[$i][0] $back[$i][1] "edgeStyle=none;html=1;strokeColor=$CubeColor;strokeWidth=2;$dash`endArrow=none;" | Out-Null
    }
    foreach ($p in $front + $back) { Add-Dot ($p[0] - 5) ($p[1] - 5) 10 $CubeColor $CubeColor 1.8 | Out-Null }

    $anchor = Add-Dot ($X + $W * .31) ($Y + $H * .40) 22 $AnchorColor '#FFFFFF' 1.8
    $positive = Add-Dot ($X + $W * .48) ($Y + $H * .54) 18 $PositiveColor '#FFFFFF' 1.8
    Add-Dot ($X + $W * .64) ($Y + $H * .67) 18 $NegativeColor '#202124' 1.8 | Out-Null
    $hardOuter = Add-Dot ($X + $W * .66) ($Y + $H * .39) 30 '#FFFFFF' $HardColor 3
    Add-Dot ($X + $W * .66 + 7) ($Y + $H * .39 + 7) 16 '#FFFFFF' $HardColor 3 | Out-Null

    Add-Edge $positive $anchor "edgeStyle=none;html=1;strokeColor=$PositiveColor;strokeWidth=2.2;endArrow=block;endFill=1;" | Out-Null
    Add-Edge $hardOuter $anchor "edgeStyle=none;html=1;strokeColor=$HardColor;strokeWidth=3;endArrow=block;endFill=1;" | Out-Null
}

function Add-LossBox {
    param(
        [string]$Latex,
        [double]$X, [double]$Y, [double]$W, [double]$H,
        [string]$Stroke,
        [double]$Size = 34
    )
    return Add-Vertex ('$$' + $Latex + '$$') $X $Y $W $H "rounded=1;arcSize=8;whiteSpace=wrap;html=1;strokeColor=$Stroke;strokeWidth=2;fillColor=#FFFFFF;fontFamily=Helvetica;fontSize=$Size;fontColor=#202124;align=center;verticalAlign=middle;spacing=4;"
}

$blue = '#0B57D0'
$textOrange = '#B43A00'
$green = '#137333'
$purple = '#5B21B6'
$hardRed = '#B91C1C'
$anchorBlue = '#0B57D0'
$positiveTeal = '#006D77'
$gray = '#3F3F3F'
$black = '#202124'
$lossPink = '#AD1457'
$panelBlue = '#2F5DA8'

$panelStyle = "rounded=1;arcSize=5;whiteSpace=wrap;html=1;strokeColor=$panelBlue;strokeWidth=1.8;fillColor=#FFFFFF;"
$classifierStyle = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;strokeColor=#5F6368;strokeWidth=1.8;fillColor=none;dashed=1;dashPattern=8 5;"
$interfaceStyle = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;strokeColor=$green;strokeWidth=1.8;fillColor=#F6FBF7;dashed=1;dashPattern=8 5;"
$edgeBlue = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$blue;strokeWidth=2.2;endArrow=block;endFill=1;endSize=12;"
$edgeOrange = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$textOrange;strokeWidth=2.2;endArrow=block;endFill=1;endSize=12;"
$edgeBlack = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$black;strokeWidth=2;endArrow=block;endFill=1;endSize=12;"
$edgeGreen = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$green;strokeWidth=2;endArrow=block;endFill=1;endSize=12;"
$edgeGreenDash = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$green;strokeWidth=2;dashed=1;dashPattern=8 5;endArrow=block;endFill=1;endSize=12;"
$edgePurpleDash = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=$purple;strokeWidth=2;dashed=1;dashPattern=8 5;endArrow=block;endFill=1;endSize=12;"

# Compact, paper-aligned single-axis layout. The three stages are training
# annotations over one shared model path, not three duplicated networks.
$mainPanel = Add-Vertex '' 5 7 1682 835 $panelStyle

$badge1 = Add-Module 'Stage 1<br>Classification' 40 20 360 75 $blue 31 '#F7FAFF'
$badge2 = Add-Module 'Stage 2<br>Projector pretraining' 640 20 420 75 $purple 31 '#FAF7FF'
$badge3 = Add-Module 'Stage 3<br>Joint calibration' 1220 20 430 75 $lossPink 31 '#FFF7FA'
Add-FreeEdge 400 58 640 58 $edgePurpleDash | Out-Null
Add-FreeEdge 1060 58 1220 58 $edgePurpleDash | Out-Null

# ---------------- Shared image/text classification path ----------------
Add-Text 'Image' 20 155 120 42 31 $blue $true | Out-Null
$image = Add-ImageShape $InputImagePath 20 205 120 125 $blue
Add-Text 'Text' 20 390 120 42 31 $textOrange $true | Out-Null
$textInput = Add-Module 'Text<br>\(\mathbf{t}_{i}\)' 20 440 120 100 $textOrange 31

$classifier = Add-Vertex '' 160 135 260 455 $classifierStyle
Add-Text 'Semantic<br>Classifier' 160 595 260 58 31 $black $true | Out-Null
$clipImage = Add-Module 'CLIP<br>Image<br>Encoder' 175 180 115 145 $blue 31
$imageHead = Add-Module 'Image<br>Head<br>\(A_{v}\)' 305 200 105 105 $blue 31
$clipText = Add-Module 'CLIP<br>Text<br>Encoder' 175 400 115 145 $textOrange 31
$textHead = Add-Module 'Text<br>Head<br>\(A_{t}\)' 305 420 105 105 $textOrange 31
Add-Edge $image $clipImage $edgeBlue | Out-Null
Add-Edge $clipImage $imageHead $edgeBlue | Out-Null
Add-Edge $textInput $clipText $edgeOrange | Out-Null
Add-Edge $clipText $textHead $edgeOrange | Out-Null

# ---------------- Explicit C-dimensional label-semantic interface ----------------
$interface = Add-Vertex '' 445 120 275 500 $interfaceStyle
Add-Text 'Label Semantic<br>Interface' 455 130 255 70 31 $green $true | Out-Null
$cv = Add-Module '\(\hat{\mathbf{c}}^{v}\in\mathbb{R}^{C}\)' 460 220 245 70 $blue 31 '#FFFFFF'
Add-Text 'Training / diagnostic only' 455 305 255 45 31 $green $true | Out-Null
$c = Add-Module '\(\mathbf{c}\in\{0,1\}^{C}\)' 460 360 245 70 $green 31 '#F6FBF7'
$ct = Add-Module '\(\hat{\mathbf{c}}^{t}\in\mathbb{R}^{C}\)' 460 500 245 70 $textOrange 31 '#FFFFFF'
Add-Edge $imageHead $cv $edgeBlue | Out-Null
Add-Edge $textHead $ct $edgeOrange | Out-Null
Add-FreeEdge 460 395 420 395 $edgeGreenDash | Out-Null

# ---------------- One projector shared by all three semantic inputs ----------------
$projector = Add-Module 'Shared Label<br>Projector<br>\(P_{K}\)<br>\(\mathbb{R}^{C}\!\rightarrow\!\mathbb{R}^{K}\)' 750 315 175 215 $purple 31
Add-Edge $cv $projector $edgeBlue | Out-Null
Add-Edge $c $projector $edgeGreen | Out-Null
Add-Edge $ct $projector $edgeOrange | Out-Null

$hv = Add-Module '\(\mathbf{h}^{v}\in\mathbb{R}^{K}\)' 955 220 230 70 $blue 31 '#FFFFFF'
$hc = Add-Module '\(\mathbf{h}^{c}\in\mathbb{R}^{K}\)' 955 360 230 70 $purple 31 '#FFFFFF'
$ht = Add-Module '\(\mathbf{h}^{t}\in\mathbb{R}^{K}\)' 955 500 230 70 $textOrange 31 '#FFFFFF'
Add-Edge $projector $hv $edgeBlue | Out-Null
Add-Edge $projector $hc $edgeBlack | Out-Null
Add-Edge $projector $ht $edgeOrange | Out-Null

# ---------------- Shared continuous hash space and three short output branches ----------------
Add-Text 'Continuous<br>Hash Space' 1190 120 225 80 31 $purple $true | Out-Null
Add-HashSpace 1200 200 210 390 $purple $anchorBlue $positiveTeal $hardRed $gray
Add-FreeEdge 1185 255 1210 255 $edgeBlue | Out-Null
Add-FreeEdge 1185 395 1210 395 $edgeBlack | Out-Null
Add-FreeEdge 1185 535 1210 535 $edgeOrange | Out-Null

$quantizerV = Add-Module '\(Q(\cdot)\)' 1430 220 80 70 $purple 31
$bvIds = @(Add-Vector @('1','...','-1') 1525 223 150 64 $gray 31 $true)
Add-MathText '\mathbf{b}^{v}' 1545 172 100 45 34 $blue | Out-Null
Add-FreeEdge 1410 255 1430 255 $edgeBlack | Out-Null
Add-FreeEdge 1510 255 1525 255 $edgeBlack | Out-Null

$quantizerC = Add-Module '\(Q(\cdot)\)' 1430 360 80 70 $purple 31
$bcIds = @(Add-Vector @('1','...','-1') 1525 363 150 64 $gray 31 $true)
Add-MathText '\mathbf{b}^{c}' 1545 312 100 45 34 $purple | Out-Null
Add-FreeEdge 1410 395 1430 395 $edgeBlack | Out-Null
Add-FreeEdge 1510 395 1525 395 $edgeBlack | Out-Null

$quantizerT = Add-Module '\(Q(\cdot)\)' 1430 500 80 70 $purple 31
$btIds = @(Add-Vector @('1','...','-1') 1525 503 150 64 $gray 31 $true)
Add-MathText '\mathbf{b}^{t}' 1545 452 100 45 34 $textOrange | Out-Null
Add-FreeEdge 1410 535 1430 535 $edgeBlack | Out-Null
Add-FreeEdge 1510 535 1525 535 $edgeBlack | Out-Null

Add-Text 'Hard-positive<br>reweighting' 1180 595 250 70 31 $hardRed $true | Out-Null
$retrieval = Add-Vertex 'Hamming Retrieval<br><font color="#0B57D0"><i>I &rarr; T</i></font><br><font color="#B43A00"><i>T &rarr; I</i></font>' 1470 650 200 130 "rounded=1;whiteSpace=wrap;html=1;arcSize=7;strokeColor=$blue;strokeWidth=2;fillColor=#FFFFFF;fontFamily=Helvetica;fontSize=31;fontColor=$black;align=center;verticalAlign=middle;spacing=5;"
Add-Edge $bvIds[-1] $retrieval $edgeBlack | Out-Null
Add-Edge $btIds[-1] $retrieval $edgeBlack | Out-Null

# ---------------- Stage objectives: annotations, not processing arrows ----------------
$loss1 = Add-LossBox '\mathcal{L}_{1}=\mathcal{L}_{\mathrm{cls}}' 170 700 250 75 $lossPink 34
$loss2 = Add-LossBox '\mathcal{L}_{2}=\mathcal{L}_{\mathrm{hp}}^{c}+w_{q}\mathcal{L}_{q}^{c}' 470 690 360 85 $lossPink 34
$loss3 = Add-LossBox '\mathcal{L}_{3}=\mathcal{L}_{\mathrm{hp}}^{vt}+w_{q}\left(\mathcal{L}_{q}^{v}+\mathcal{L}_{q}^{t}\right)' 860 690 500 85 $lossPink 34

$rootCells = "<mxCell id=`"0`"/><mxCell id=`"1`" parent=`"0`"/>" + ($script:cells -join '')
$xml = @"
<mxfile host="app.diagrams.net" modified="$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss.fffZ')" agent="Codex" version="24.7.17" type="device" compressed="false">
  <diagram id="cmr-model" name="Three-Stage Framework">
    <mxGraphModel dx="1692" dy="850" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1692" pageHeight="850" math="1" shadow="0">
      <root>$rootCells</root>
    </mxGraphModel>
  </diagram>
</mxfile>
"@

$dir = Split-Path -Parent $OutputPath
New-Item -ItemType Directory -Force -Path $dir | Out-Null
[IO.File]::WriteAllText($OutputPath, $xml, (New-Object Text.UTF8Encoding($false)))
Write-Output "Saved: $OutputPath"
Write-Output "Cells: $($script:nextId - 2)"

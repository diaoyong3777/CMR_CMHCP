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

# Publication layout. At 6.975 in double-column width, one Draw.io unit is
# approximately 0.298 pt. The minimum source font (31) becomes 9.25 pt and
# the minimum visible stroke (1.8) becomes 0.54 pt.
$stage1 = Add-Vertex '' 5 7 817 678 $panelStyle
$stage2 = Add-Vertex '' 828 7 859 678 $panelStyle
$stage3 = Add-Vertex '' 5 695 1682 650 $panelStyle
$legendPanel = Add-Vertex '' 5 1355 1682 150 $panelStyle

Add-Text 'Stage 1   Semantic Classification' 55 17 720 50 38 $black $true | Out-Null
Add-Text 'Stage 2   Label-to-Hash Projection' 985 17 610 50 38 $black $true | Out-Null
Add-Text 'Stage 3   Classification-Projection Joint Calibration' 350 707 990 50 38 $black $true | Out-Null

# ---------------- Stage 1 ----------------
Add-Text 'Image' 15 80 125 42 31 $blue $true | Out-Null
$image1 = Add-ImageShape $InputImagePath 20 130 120 125 $blue
Add-Text 'Text' 15 270 125 42 31 $textOrange $true | Out-Null
$text1 = Add-Module 'A couple<br>of men<br>riding<br>horses<br>on top of<br>a green<br>field.' 10 325 140 330 $textOrange 31

Add-Vertex '' 155 85 250 440 $classifierStyle | Out-Null
Add-Text 'Semantic<br>Classifier' 155 530 250 55 31 $black $true | Out-Null
$clipImage1 = Add-Module 'CLIP<br>Image<br>Encoder' 165 125 110 155 $blue 31
$imageAdapter1 = Add-Module 'Image<br>Adapter' 285 145 110 115 $blue 31
$clipText1 = Add-Module 'CLIP<br>Text<br>Encoder' 165 350 110 155 $textOrange 31
$textAdapter1 = Add-Module 'Text<br>Adapter' 285 370 110 115 $textOrange 31

Add-Edge $image1 $clipImage1 $edgeBlue | Out-Null
Add-Edge $clipImage1 $imageAdapter1 $edgeBlue | Out-Null
Add-FreeEdge 150 440 165 440 $edgeOrange | Out-Null
Add-Edge $clipText1 $textAdapter1 $edgeOrange | Out-Null

Add-Text 'Label<br>Prediction' 420 88 205 72 31 $blue $true | Out-Null
Add-MathText '\hat{\mathbf{c}}^{v}' 485 150 80 42 34 $blue | Out-Null
$predV1Ids = @(Add-Vector @('0.72','...','0.43') 420 198 205 64 $blue 31)
Add-Text 'Label<br>Prediction' 420 303 205 72 31 $textOrange $true | Out-Null
Add-MathText '\hat{\mathbf{c}}^{t}' 485 365 80 42 34 $textOrange | Out-Null
$predT1Ids = @(Add-Vector @('-0.1','...','0.3') 420 413 205 64 $textOrange 31)
Add-Edge $imageAdapter1 $predV1Ids[0] $edgeBlue | Out-Null
Add-Edge $textAdapter1 $predT1Ids[0] $edgeOrange | Out-Null

$interface = Add-Vertex '' 640 115 172 390 $interfaceStyle
Add-Text 'Label<br>Semantic<br>Interface' 650 128 152 108 31 $green $true | Out-Null
Add-Text 'Ground<br>truth<br>label' 650 238 152 108 31 $green $true | Out-Null
$trueLabelIds = @(Add-Vector @('1','...','0') 651 350 150 60 $green 31)
Add-MathText '\mathbf{c}' 650 414 152 40 31 $green | Out-Null
Add-MathText '\in\{0,1\}^{C}' 650 454 152 45 31 $green | Out-Null

$loss1 = Add-LossBox '\mathcal{L}_{1}=\mathcal{L}_{\mathrm{cls}}' 420 520 270 75 $lossPink 34
Add-FreeEdge 726 505 726 558 "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=$green;strokeWidth=2;dashed=1;dashPattern=8 5;endArrow=none;" | Out-Null
Add-FreeEdge 726 558 690 558 $edgeGreenDash | Out-Null

# ---------------- Stage 2 ----------------
Add-MathText '\mathbf{c}' 806 242 42 48 34 $green | Out-Null
$projector2 = Add-Module 'Label<br>Projector<br>\(P_{K}\)<br>\(\mathbb{R}^{C}\!\rightarrow\!\mathbb{R}^{K}\)' 850 150 170 215 $purple 31
Add-FreeEdge 812 267 850 267 $edgeGreen | Out-Null

Add-MathText '\mathbf{h}^{c}' 1080 155 100 48 34 $purple | Out-Null
$hcIds = @(Add-Vector @('0.32','...','-0.26') 1035 215 245 64 $purple 31)
Add-FreeEdge 1020 247 1035 247 $edgeBlack | Out-Null

Add-Text 'Continuous<br>Hash Space' 1270 65 250 80 31 $purple $true | Out-Null
Add-HashSpace 1280 145 220 270 $purple $anchorBlue $positiveTeal $hardRed $gray
Add-FreeEdge 1280 247 1290 247 $edgeBlack | Out-Null
Add-Text 'Hard-positive<br>target<br>reweighting' 1510 165 165 135 31 $hardRed $true | Out-Null
Add-MathText '\mathcal{L}_{\mathrm{hp}}^{c}' 1535 305 115 52 34 $hardRed | Out-Null

$loss2 = Add-LossBox '\mathcal{L}_{2}=\mathcal{L}_{\mathrm{hp}}^{c}+w_{q}\mathcal{L}_{q}^{c}' 1035 495 335 82 $lossPink 34
$quantizer2 = Add-Module '\(Q(\cdot)\)' 1400 497 90 78 $purple 31
$bcIds = @(Add-Vector @('1','...','-1') 1510 504 165 64 $gray 31 $true)
Add-FreeEdge 1370 536 1400 536 $edgeBlack | Out-Null
Add-FreeEdge 1490 536 1510 536 $edgeBlack | Out-Null

Add-FreeEdge 935 365 935 695 "edgeStyle=none;html=1;strokeColor=$purple;strokeWidth=2;dashed=1;dashPattern=8 5;endArrow=block;endFill=1;" | Out-Null
Add-Text 'to Stage 3' 945 630 150 45 31 $purple $false 'left' | Out-Null

# ---------------- Stage 3 ----------------
Add-Text 'Image' 15 765 125 42 31 $blue $true | Out-Null
$image3 = Add-ImageShape $InputImagePath 20 815 120 125 $blue
Add-Text 'Text' 15 950 125 42 31 $textOrange $true | Out-Null
$text3 = Add-Module 'A couple<br>of men<br>riding<br>horses<br>on top of<br>a green<br>field.' 10 998 140 330 $textOrange 31

Add-Vertex '' 155 765 250 465 $classifierStyle | Out-Null
Add-Text 'Semantic<br>Classifier' 155 1233 250 55 31 $black $true | Out-Null
$clipImage3 = Add-Module 'CLIP<br>Image<br>Encoder' 165 805 110 155 $blue 31
$imageAdapter3 = Add-Module 'Image<br>Adapter' 285 825 110 115 $blue 31
$clipText3 = Add-Module 'CLIP<br>Text<br>Encoder' 165 1025 110 155 $textOrange 31
$textAdapter3 = Add-Module 'Text<br>Adapter' 285 1045 110 115 $textOrange 31
Add-Edge $image3 $clipImage3 $edgeBlue | Out-Null
Add-Edge $clipImage3 $imageAdapter3 $edgeBlue | Out-Null
Add-FreeEdge 150 1105 165 1105 $edgeOrange | Out-Null
Add-Edge $clipText3 $textAdapter3 $edgeOrange | Out-Null

Add-Text 'Label<br>Prediction' 420 767 205 72 31 $blue $true | Out-Null
Add-MathText '\hat{\mathbf{c}}^{v}' 485 830 80 42 34 $blue | Out-Null
$predV3Ids = @(Add-Vector @('0.45','...','0.31') 420 878 205 64 $blue 31)
Add-Text 'Label<br>Prediction' 420 992 205 72 31 $textOrange $true | Out-Null
Add-MathText '\hat{\mathbf{c}}^{t}' 485 1055 80 42 34 $textOrange | Out-Null
$predT3Ids = @(Add-Vector @('-0.2','...','-0.16') 420 1103 205 64 $textOrange 31)
Add-Edge $imageAdapter3 $predV3Ids[0] $edgeBlue | Out-Null
Add-Edge $textAdapter3 $predT3Ids[0] $edgeOrange | Out-Null

$projector3 = Add-Module 'Label<br>Projector<br>\(P_{K}\)<br>\(\mathbb{R}^{C}\!\rightarrow\!\mathbb{R}^{K}\)' 650 900 160 215 $purple 31
Add-Edge $predV3Ids[-1] $projector3 $edgeBlue | Out-Null
Add-Edge $predT3Ids[-1] $projector3 $edgeOrange | Out-Null

Add-MathText '\mathbf{h}^{v}' 835 820 100 48 34 $blue | Out-Null
$hvIds = @(Add-Vector @('0.21','...','0.92') 820 878 245 64 $blue 31)
Add-MathText '\mathbf{h}^{t}' 835 1045 100 48 34 $textOrange | Out-Null
$htIds = @(Add-Vector @('-0.18','...','-0.81') 820 1103 245 64 $textOrange 31)
Add-Edge $projector3 $hvIds[0] $edgeBlue | Out-Null
Add-Edge $projector3 $htIds[0] $edgeOrange | Out-Null

Add-Text 'Continuous<br>Hash Space' 1065 765 230 80 31 $purple $true | Out-Null
Add-HashSpace 1080 845 200 310 $purple $anchorBlue $positiveTeal $hardRed $gray
Add-FreeEdge 1065 910 1090 910 $edgeBlue | Out-Null
Add-FreeEdge 1065 1135 1090 1135 $edgeOrange | Out-Null
Add-Text 'Hard-positive<br>reweighting' 1080 1165 220 80 31 $hardRed $true | Out-Null
Add-MathText '\mathcal{L}_{\mathrm{hp}}^{vt}' 1135 1237 110 52 34 $hardRed | Out-Null

$quantizerV = Add-Module '\(Q(\cdot)\)' 1320 835 90 80 $purple 31
$bvIds = @(Add-Vector @('1','...','-1') 1430 843 145 64 $gray 31 $true)
Add-MathText '\mathbf{b}^{v}' 1445 785 100 48 34 $blue | Out-Null
Add-FreeEdge 1280 875 1320 875 $edgeBlack | Out-Null
Add-FreeEdge 1410 875 1430 875 $edgeBlack | Out-Null

$quantizerT = Add-Module '\(Q(\cdot)\)' 1320 1120 90 80 $purple 31
$btIds = @(Add-Vector @('1','...','-1') 1430 1128 145 64 $gray 31 $true)
Add-MathText '\mathbf{b}^{t}' 1445 1070 100 48 34 $textOrange | Out-Null
Add-FreeEdge 1280 1160 1320 1160 $edgeBlack | Out-Null
Add-FreeEdge 1410 1160 1430 1160 $edgeBlack | Out-Null

$retrieval = Add-Vertex 'Hamming<br>Retrieval<br><font color="#0B57D0"><i>I &rarr; T</i></font><br><font color="#B43A00"><i>T &rarr; I</i></font>' 1530 945 145 150 "rounded=1;whiteSpace=wrap;html=1;arcSize=7;strokeColor=$blue;strokeWidth=2;fillColor=#FFFFFF;fontFamily=Helvetica;fontSize=31;fontColor=$black;align=center;verticalAlign=middle;spacing=5;"
Add-Edge $bvIds[-1] $retrieval $edgeBlack | Out-Null
Add-Edge $btIds[-1] $retrieval $edgeBlack | Out-Null

$loss3 = Add-LossBox '\mathcal{L}_{3}=\mathcal{L}_{\mathrm{hp}}^{vt}+w_{q}\left(\mathcal{L}_{q}^{v}+\mathcal{L}_{q}^{t}\right)' 430 1245 560 82 $lossPink 34

# ---------------- Legend ----------------
$legendTop = 1375
Add-Dot 25 ($legendTop + 8) 28 $anchorBlue '#FFFFFF' 1.8 | Out-Null
Add-Text 'Anchor' 65 $legendTop 125 45 31 $black $false 'left' | Out-Null
Add-Dot 210 ($legendTop + 8) 28 $positiveTeal '#FFFFFF' 1.8 | Out-Null
Add-Text 'Positive' 250 $legendTop 150 45 31 $black $false 'left' | Out-Null
Add-Dot 430 ($legendTop + 3) 38 '#FFFFFF' $hardRed 3 | Out-Null
Add-Dot 439 ($legendTop + 12) 20 '#FFFFFF' $hardRed 3 | Out-Null
Add-Text 'Hard positive' 480 $legendTop 200 45 31 $black $false 'left' | Out-Null
Add-Dot 700 ($legendTop + 8) 28 $gray '#202124' 1.8 | Out-Null
Add-Text 'Negative' 740 $legendTop 150 45 31 $black $false 'left' | Out-Null
Add-FreeEdge 920 ($legendTop + 23) 990 ($legendTop + 23) $edgeBlue | Out-Null
Add-Text 'Image path' 1010 $legendTop 165 45 31 $black $false 'left' | Out-Null
Add-FreeEdge 1195 ($legendTop + 23) 1265 ($legendTop + 23) $edgeOrange | Out-Null
Add-Text 'Text path' 1285 $legendTop 165 45 31 $black $false 'left' | Out-Null

$legendBottom = 1440
Add-FreeEdge 25 ($legendBottom + 22) 105 ($legendBottom + 22) "edgeStyle=none;html=1;strokeColor=$green;strokeWidth=2;endArrow=none;" | Out-Null
Add-Text 'Label interface / supervision' 125 $legendBottom 355 45 31 $black $false 'left' | Out-Null
Add-Vertex '' 510 ($legendBottom + 4) 70 38 "rounded=1;arcSize=6;whiteSpace=wrap;html=1;strokeColor=$purple;strokeWidth=1.8;fillColor=#FFFFFF;" | Out-Null
Add-Text 'Projection / hash space' 600 $legendBottom 330 45 31 $black $false 'left' | Out-Null
Add-Vertex '' 970 ($legendBottom + 4) 70 38 "rounded=1;arcSize=6;whiteSpace=wrap;html=1;strokeColor=$lossPink;strokeWidth=1.8;fillColor=#FFFFFF;" | Out-Null
Add-Text 'Loss function' 1060 $legendBottom 220 45 31 $black $false 'left' | Out-Null
Add-FreeEdge 1320 ($legendBottom + 22) 1390 ($legendBottom + 22) "edgeStyle=none;html=1;strokeColor=$purple;strokeWidth=2;dashed=1;dashPattern=8 5;endArrow=block;endFill=1;" | Out-Null
Add-Text 'Parameter initialization' 1410 $legendBottom 265 45 31 $black $false 'left' | Out-Null

$rootCells = "<mxCell id=`"0`"/><mxCell id=`"1`" parent=`"0`"/>" + ($script:cells -join '')
$xml = @"
<mxfile host="app.diagrams.net" modified="$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss.fffZ')" agent="Codex" version="24.7.17" type="device" compressed="false">
  <diagram id="cmr-model" name="Three-Stage Framework">
    <mxGraphModel dx="1692" dy="1510" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1692" pageHeight="1510" math="1" shadow="0">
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

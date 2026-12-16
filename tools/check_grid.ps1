param(
    [ValidateSet('position','schema','summary','files','events','round','game','segment','sample','ability','charges','officialFiles')]
    [string]$Check='position',
    [ValidatePattern('^[0-9]+$')][string]$SeriesId='2881142'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$path = Join-Path $PSScriptRoot '..\data\grid\key.dpapi'
$plain = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($path),$null,'CurrentUser')
$headers = @{'x-api-key'=[Text.Encoding]::UTF8.GetString($plain)}
function Get-GridResult([string]$route,[string]$query) {
    try {
        $uri = "https://api-op.grid.gg/$route"
        if ($Check -eq 'officialFiles') { $uri = "https://api.grid.gg/file-download/list/$SeriesId" }
        if ($query) {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $uri -Headers $headers -Method Post -ContentType 'application/json' -Body (@{query=$query}|ConvertTo-Json) -MaximumRedirection 0 -TimeoutSec 25
        } else {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $uri -Headers $headers -MaximumRedirection 0 -TimeoutSec 15
        }
        foreach ($k in $response.Headers.Keys) {
            if ($k -match 'ratelimit|retry-after') { Write-Host $k $response.Headers[$k] }
        }
        $result=$response.Content | ConvertFrom-Json
        foreach ($errorItem in $result.errors) {
            $msg = ([string]$errorItem.message).Replace($headers['x-api-key'],'[redacted]')
            Write-Host ($msg.Substring(0,[Math]::Min(170,$msg.Length)))
        }
        if ($result.errors) { exit 1 }
        return $result
    } catch {
        Write-Host $route 'HTTP' ([int]$_.Exception.Response.StatusCode) $_.Exception.GetType().Name
        exit 1
    }
}
if ($Check -ne 'summary') {
    $cache = Join-Path $PSScriptRoot "../data/grid/$SeriesId-$Check.json"
    $query = switch ($Check) {
        'position' { '{seriesState(id:"ID"){finished games{id teams{players{id ... on GamePlayerStateValorant {position{x y}}}}}}}' }
        'schema' { '{root:__schema{queryType{fields{name args{name}}}}}' }
        'game' { '{game:__type(name:"GamePlayerStateValorant"){fields{name}}}' }
        'round' { '{round:__type(name:"SegmentPlayerStateValorant"){fields{name}}}' }
        'segment' { '{round:__type(name:"SegmentState"){fields{name}}}' }
        'sample' { '{seriesState(id:"ID"){games{teams{players{... on GamePlayerStateValorant{character{name} abilities{__typename} currentHealth currentArmor}}} segments{startedAt segments{type} teams{players{... on SegmentPlayerStateValorant{currentHealth currentArmor}}}}}}}' }
        'ability' { '{game:__type(name:"AbilityValorant"){fields{name}}}' }
        'charges' { '{seriesState(id:"ID"){games{teams{players{... on GamePlayerStateValorant{character{name} abilities{... on AbilityValorant{name ready charges}}}}}}}}' }
        'events' { '{seriesState(id:"ID"){games{segments{events{__typename}}}}}' }
    }
    if (Test-Path -LiteralPath $cache) {
        $data = Get-Content -LiteralPath $cache -Raw | ConvertFrom-Json
    } else {
        if ($Check -in 'files','officialFiles') { $data = (Get-GridResult "file-download/list/$SeriesId" '').files | Select-Object id,status }
        else { $data = (Get-GridResult 'live-data-feed/series-state/graphql' $query.Replace('ID',$SeriesId)).data }
        if (!$data) { throw 'No data returned' }
        $data | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $cache -Encoding UTF8
    }
    if ($Check -eq 'position') {
        Write-Host 'Finished' $data.seriesState.finished
        foreach ($game in $data.seriesState.games) {
            $players=@($game.teams.players)
            $located=@($players | Where-Object {$null -ne $_.position.x -and $null -ne $_.position.y})
            Write-Host 'Map' $game.id 'players' $players.Count 'located' $located.Count 'example' ($located | Select-Object -First 1).position
        }
    } elseif ($Check -eq 'charges') {
        Write-Host ($data.seriesState.games[0].teams[0].players[0] | ConvertTo-Json -Compress -Depth 5)
        Write-Host 'Ability records' @($data.seriesState.games.teams.players.abilities).Count
    } elseif ($Check -eq 'sample') {
        $games=$data.seriesState.games
        Write-Host 'Example' ($games[0].teams[0].players[0] | ConvertTo-Json -Compress -Depth 5)
        $rounds=$games.segments
        Write-Host 'Rounds' $rounds.Count 'nested segments' @($rounds.segments).Count 'first' $rounds[0].startedAt
        $rows=@($rounds.teams.players)
        Write-Host 'Player records' $rows.Count 'health' @($rows|Where-Object {$null -ne $_.currentHealth}).Count 'armor' @($rows|Where-Object {$null -ne $_.currentArmor}).Count
    } elseif ($Check -in 'schema','game','round','segment','ability') {
        Write-Host ($data.root.queryType.fields | ConvertTo-Json -Depth 6 -Compress)
        Write-Host 'Map' $data.game.fields.name
        Write-Host 'Round' $data.round.fields.name
    } else { $data | Select-Object -First 5 }
    exit
}
$res=Get-GridResult 'central-data/graphql' '{allSeries(first:5, filter:{titleId:"6",startTimeScheduled:{gte:"2026-03-01T00:00:00Z",lte:"2026-03-16T00:00:00Z"}}){totalCount edges{node{id startTimeScheduled teams{baseInfo{name}}}}}}'
Write-Host 'March 1-15 VALORANT series:' $res.data.allSeries.totalCount
$series=$res.data.allSeries.edges | Select-Object -First 1
$seriesId=$series.node.id
if ($seriesId -match '^[0-9]+$') {
    Write-Host $seriesId $series.node.teams.baseInfo.name
    $state=Get-GridResult 'live-data-feed/series-state/graphql' ('{seriesState(id:"'+$seriesId+'"){finished games{id teams{score players{id kills deaths}}}}}')
    Write-Host 'Finished:' $state.data.seriesState.finished 'maps:' $state.data.seriesState.games.Count
    $files=Get-GridResult "file-download/list/$seriesId" ''
    $files.files | Select-Object id,status
    $query='{seriesState(id:"'+$seriesId+'"){games{__typename segments{__typename teams{__typename players{__typename}}} teams{players{__typename}}}}}'
    $detail=(Get-GridResult 'live-data-feed/series-state/graphql' $query).data.seriesState.games[0]
    Write-Host 'segments' $detail.segments.Count
    $query='{seriesState(id:"'+$seriesId+'"){games{segments{type teams{won side players{id kills deaths}}}}}}'
    $detail=Get-GridResult 'live-data-feed/series-state/graphql' $query
    if ($detail.data.seriesState.games) {
        foreach ($game in $detail.data.seriesState.games) {Write-Host 'Rounds' $game.segments.Count 'type' $game.segments[0].type 'sides' $game.segments[0].teams.side 'winner flags' $game.segments[0].teams.won 'kills' $game.segments[0].teams.players.kills}
    }
    $query='{seriesState(id:"'+$seriesId+'"){games{teams{players{... on GamePlayerStateValorant {position{x y}}}}}}}'
    $details=Get-GridResult 'live-data-feed/series-state/graphql' $query
    if ($details.data.seriesState.games) { $details.data.seriesState.games[0].teams[0].players[0] | Select-Object position | Format-List }
}

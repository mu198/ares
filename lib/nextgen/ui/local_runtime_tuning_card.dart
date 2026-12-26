// On-device model tuning and diagnostics: tool-list size, the speeds of the
// last reply and why Android last ended one of the app's processes.
import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../theme/nextgen_theme.dart';
import 'widgets.dart';

class LocalRuntimeTuningCard extends StatefulWidget {
  const LocalRuntimeTuningCard({
    super.key,
    required this.running,
    this.channel = const MethodChannel('com.hermesagent.ares/local_runtime'),
  });

  final bool running;
  final MethodChannel channel;

  @override
  State<LocalRuntimeTuningCard> createState() => _LocalRuntimeTuningCardState();
}

class _LocalRuntimeTuningCardState extends State<LocalRuntimeTuningCard> {
  String _profile = 'compact';
  bool _restartNeeded = false;
  bool _unavailable = false;
  Map<String, Object?> _worker = const {};
  List<Map<Object?, Object?>> _exits = const [];
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    unawaited(_refresh());
    _timer = Timer.periodic(const Duration(seconds: 3), (_) => _refresh());
  }

  @override
  void didUpdateWidget(LocalRuntimeTuningCard old) {
    super.didUpdateWidget(old);
    if (old.running && !widget.running) _restartNeeded = false;
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  bool get _de => Localizations.localeOf(context).languageCode == 'de';
  String _t(String de, String en) => _de ? de : en;

  Future<void> _refresh() async {
    try {
      final raw = await widget.channel.invokeMethod<Map<Object?, Object?>>(
        'getDiagnostics',
      );
      if (!mounted || raw == null) return;
      final worker = jsonDecode((raw['worker'] as String?) ?? '{}');
      final exits = raw['exits'];
      setState(() {
        _unavailable = false;
        _profile = (raw['toolProfile'] as String?) ?? _profile;
        _worker = worker is Map ? worker.cast<String, Object?>() : const {};
        _exits = exits is List
            ? exits.whereType<Map<Object?, Object?>>().toList()
            : const [];
      });
    } on MissingPluginException {
      _timer?.cancel();
      if (mounted) setState(() => _unavailable = true);
    } on Exception {
      // Keep the last answer; the next refresh tries again.
    }
  }

  Future<void> _select(String profile) async {
    try {
      final raw = await widget.channel.invokeMethod<Map<Object?, Object?>>(
        'setToolProfile',
        {'profile': profile},
      );
      if (!mounted || raw?['ok'] != true) return;
      setState(() {
        _profile = profile;
        _restartNeeded = raw?['restartNeeded'] == true;
      });
    } on Exception {
      // The selection stays as it was.
    }
  }

  static num _num(Object? value) => value is num ? value : 0;

  String? _speedText() {
    final last = _worker['last_generation'];
    if (last is! Map || _num(last['prompt_tokens']) <= 0) return null;
    final cached = _num(last['cached_tokens']);
    final fresh = _num(last['prompt_tokens']) - cached;
    final seconds = (_num(last['prefill_ms']) / 1000).toStringAsFixed(1);
    return _t(
      'Lesen: $fresh neue Token in $seconds s '
          '(${last['prefill_tok_s']} tok/s), $cached wiederverwendet\n'
          'Schreiben: ${last['completion_tokens']} Token '
          '(${last['decode_tok_s']} tok/s)',
      'Reading: $fresh new tokens in $seconds s '
          '(${last['prefill_tok_s']} tok/s), $cached reused\n'
          'Writing: ${last['completion_tokens']} tokens '
          '(${last['decode_tok_s']} tok/s)',
    );
  }

  String _exitText(Map<Object?, Object?> exit) {
    final at = DateTime.fromMillisecondsSinceEpoch(
      _num(exit['timestamp']).toInt(),
    );
    String two(int n) => n.toString().padLeft(2, '0');
    final process = '${exit['process']}'.contains(':local_hermes')
        ? _t('Lokales Hermes', 'Local Hermes')
        : 'App';
    final rss = (_num(exit['rssKb']) / 1024).round();
    final detail = '${exit['description']}';
    return '${two(at.day)}.${two(at.month)}. ${two(at.hour)}:${two(at.minute)} '
        '$process: ${exit['reason']} (${exit['status']}), RAM $rss MB'
        '${detail.isEmpty ? '' : ' · $detail'}';
  }

  String _report() => [
    'profile=$_profile n_ctx=${_worker['n_ctx']} '
        'threads=${_worker['n_threads']} mem=${_worker['mem_kb']}',
    'last=${jsonEncode(_worker['last_generation'] ?? const {})}',
    for (final exit in _exits) _exitText(exit),
  ].join('\n');

  @override
  Widget build(BuildContext context) {
    if (_unavailable) return const SizedBox.shrink();
    final c = NgColors.of(context);
    final speed = _speedText();
    final small = NgType.bodySmall.copyWith(color: c.text2);
    return Padding(
      padding: const EdgeInsets.only(top: 12),
      child: NgCard(
        key: const ValueKey('ng-local-tuning-card'),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              _t(
                'Werkzeuge für das lokale Modell',
                'Tools for the local model',
              ),
              style: NgType.heading.copyWith(color: c.text),
            ),
            const SizedBox(height: 10),
            SegmentedButton<String>(
              showSelectedIcon: false,
              segments: [
                ButtonSegment(
                  value: 'chat',
                  label: Text(_t('Nur Chat', 'Chat')),
                ),
                ButtonSegment(
                  value: 'compact',
                  label: Text(_t('Kompakt', 'Compact')),
                ),
                ButtonSegment(value: 'full', label: Text(_t('Alle', 'All'))),
              ],
              selected: {_profile},
              onSelectionChanged: (value) => unawaited(_select(value.first)),
            ),
            const SizedBox(height: 8),
            Text(switch (_profile) {
              'chat' => _t(
                'Keine Werkzeuge. Am schnellsten.',
                'No tools. Fastest.',
              ),
              'full' => _t(
                'Alle Werkzeuge. Die erste Antwort dauert deutlich länger.',
                'All tools. The first reply takes much longer.',
              ),
              _ => _t('Websuche und Gedächtnis.', 'Web search and memory.'),
            }, style: small),
            if (_restartNeeded) ...[
              const SizedBox(height: 6),
              Text(
                _t(
                  'Gilt nach dem nächsten Start: lokales Hermes stoppen und neu starten, dann einen neuen Chat öffnen.',
                  'Applies after the next start: stop and start Local Hermes, then open a new chat.',
                ),
                style: NgType.bodySmall.copyWith(color: c.warning),
              ),
            ],
            const Divider(height: 24),
            Text(
              _t('Letzte Antwort', 'Last reply'),
              style: NgType.label.copyWith(color: c.text),
            ),
            const SizedBox(height: 4),
            Text(
              speed ?? _t('Noch keine Messung.', 'Nothing measured yet.'),
              key: const ValueKey('ng-local-speed'),
              style: small,
            ),
            if (_exits.isNotEmpty) ...[
              const SizedBox(height: 12),
              Text(
                _t('Zuletzt beendet von Android', 'Last ended by Android'),
                style: NgType.label.copyWith(color: c.text),
              ),
              const SizedBox(height: 4),
              for (final exit in _exits.take(3))
                Text(_exitText(exit), style: small),
            ],
            const SizedBox(height: 4),
            Align(
              alignment: AlignmentDirectional.centerEnd,
              child: TextButton.icon(
                onPressed: () =>
                    Clipboard.setData(ClipboardData(text: _report())),
                icon: const Icon(Icons.copy_rounded, size: 16),
                label: Text(_t('Diagnose kopieren', 'Copy diagnostics')),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

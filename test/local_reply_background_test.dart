import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hermes_android/nextgen/data/local_background_work.dart';
import 'package:hermes_android/nextgen/ui/local_runtime_tuning_card.dart';

void main() {
  test('local replies register even with cloud background work off', () async {
    final calls = <String>[];
    final sync = LocalBackgroundWorkSync(
      enabled: () => false,
      setWork: (id, {required active, label}) async {
        calls.add('$id $active');
        return true;
      },
    );
    sync.sync(
      const [LocalBackgroundWorkItem('chat:a:1', 'Hermes is working')],
      localReplies: const [
        LocalBackgroundWorkItem('local:a:2', 'Hermes is working'),
      ],
    );
    await sync.idle;
    expect(calls, ['local:a:2 true']);
    sync.sync(const []);
    await sync.idle;
    expect(calls, ['local:a:2 true', 'local:a:2 false']);
  });

  testWidgets('tuning card shows both speeds and the exit reason', (
    tester,
  ) async {
    const channel = MethodChannel('com.hermesagent.ares/local_runtime');
    final selected = <Object?>[];
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(channel, (
      call,
    ) async {
      if (call.method == 'setToolProfile') {
        selected.add((call.arguments as Map)['profile']);
        return {'ok': true, 'restartNeeded': true};
      }
      return {
        'ok': true,
        'toolProfile': selected.isEmpty ? 'compact' : selected.last,
        'worker':
            '{"last_generation":{"prompt_tokens":3400,"cached_tokens":3300,'
            '"prefill_ms":2000,"prefill_tok_s":50.0,"completion_tokens":73,'
            '"decode_tok_s":6.5}}',
        'exits': [
          {
            'process': 'x:local_hermes',
            'reason': 'low_memory',
            'status': 0,
            'description': '',
            'rssKb': 5242880,
            'timestamp': 0,
          },
        ],
      };
    });
    await tester.pumpWidget(
      MaterialApp(
        home: const Scaffold(
          body: SingleChildScrollView(
            child: SizedBox(
              width: 360,
              child: LocalRuntimeTuningCard(running: true),
            ),
          ),
        ),
      ),
    );
    await tester.pump();
    expect(find.textContaining('50.0 tok/s'), findsOneWidget);
    expect(find.textContaining('6.5 tok/s'), findsOneWidget);
    expect(find.textContaining('low_memory'), findsOneWidget);
    await tester.tap(find.text('Chat'));
    await tester.pump();
    expect(selected, ['chat']);
    expect(find.textContaining('next start'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox());
  });
}

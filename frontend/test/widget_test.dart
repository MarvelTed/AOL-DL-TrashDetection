import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:trash_sort/main.dart';

void main() {
  testWidgets('shows TrashSort while camera discovery is pending', (
    tester,
  ) async {
    final cameras = Completer<List<CameraDescription>>();

    await tester.pumpWidget(MyApp(loadCameras: () => cameras.future));

    expect(find.text('TrashSort'), findsOneWidget);
    expect(find.text('Starting camera…'), findsOneWidget);

    cameras.complete([]);
    await tester.pumpAndSettle();

    expect(find.text('Starting camera…'), findsNothing);
    expect(find.text('No camera was found on this device.'), findsOneWidget);
    expect(find.text('Try again'), findsOneWidget);
  });
}

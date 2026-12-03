import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

// Real phone: flutter run --dart-define=API=http://<YOUR_PC_IP>:5000
const _api = String.fromEnvironment('API');
final baseUrl = _api.isNotEmpty
    ? _api
    : (!kIsWeb && defaultTargetPlatform == TargetPlatform.android)
        ? 'http://10.0.2.2:5000' // Android emulator
        : 'http://127.0.0.1:5000'; // Chrome / desktop

const primary = Color(0xFF6558D3);

void main() => runApp(MaterialApp(
      title: 'Age & Gender AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorSchemeSeed: primary,
        scaffoldBackgroundColor: const Color(0xFFF5F5FA),
      ),
      home: const UploadPage(),
    ));

class UploadPage extends StatefulWidget {
  const UploadPage({super.key});

  @override
  State<UploadPage> createState() => _UploadPageState();
}

class _UploadPageState extends State<UploadPage> {
  final _picker = ImagePicker();
  XFile? _file;
  Uint8List? _bytes;
  bool _loading = false;
  double? _age;
  String? _gender;

  void _snack(String msg) {
    if (mounted) {
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text(msg), behavior: SnackBarBehavior.floating));
    }
  }

  void _reset() => setState(() => _file = _bytes = _age = _gender = null);

  Future<void> _pick(ImageSource source) async {
    try {
      final f = await _picker.pickImage(source: source, imageQuality: 85, maxWidth: 1920);
      if (f == null) return;
      final b = await f.readAsBytes();
      setState(() {
        _file = f;
        _bytes = b;
        _age = _gender = null;
      });
    } catch (e) {
      _snack('Could not select image: $e');
    }
  }

  Future<void> _predict() async {
    setState(() {
      _loading = true;
      _age = _gender = null;
    });
    try {
      final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/predict'))
        ..files.add(http.MultipartFile.fromBytes('photo', _bytes!, filename: _file!.name));
      final res = await http.Response.fromStream(
          await req.send().timeout(const Duration(seconds: 60)));
      final data = jsonDecode(res.body);
      if (res.statusCode != 200) throw data['error'] ?? 'Server error';
      setState(() {
        _age = (data['age'] as num).toDouble();
        _gender = data['gender'].toString();
      });
    } catch (e) {
      _snack('Prediction failed: $e');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Widget _pickBtn(IconData icon, String label, ImageSource src) => Expanded(
        child: OutlinedButton.icon(
          onPressed: _loading ? null : () => _pick(src),
          icon: Icon(icon),
          label: Text(label),
        ),
      );

  Widget _card(IconData icon, String title, String value, Color color) => Expanded(
        child: Card(
          color: Colors.white,
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Icon(icon, color: color, size: 30),
              const SizedBox(height: 12),
              Text(title, style: TextStyle(color: Colors.grey.shade600, fontSize: 12)),
              Text(value,
                  style: TextStyle(color: color, fontSize: 23, fontWeight: FontWeight.bold)),
            ]),
          ),
        ),
      );

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(
          title: const Text('Age & Gender AI', style: TextStyle(fontWeight: FontWeight.bold)),
        ),
        body: SafeArea(
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 650),
              child: ListView(padding: const EdgeInsets.all(20), children: [
                Container(
                  height: 300,
                  clipBehavior: Clip.antiAlias,
                  decoration: BoxDecoration(
                    color: Colors.white,
                    borderRadius: BorderRadius.circular(22),
                    border: Border.all(color: Colors.grey.shade200),
                  ),
                  child: _bytes == null
                      ? Icon(Icons.add_a_photo_outlined, size: 60, color: Colors.grey.shade400)
                      : Image.memory(_bytes!, fit: BoxFit.contain),
                ),
                const SizedBox(height: 16),
                Row(children: [
                  const SizedBox(width: 12),
                  _pickBtn(Icons.photo_library_outlined, 'Gallery', ImageSource.gallery),
                ]),
                const SizedBox(height: 16),
                FilledButton.icon(
                  onPressed: _bytes == null || _loading ? null : _predict,
                  icon: _loading
                      ? const SizedBox(
                          width: 20,
                          height: 20,
                          child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                      : const Icon(Icons.auto_awesome),
                  label: Text(_loading ? 'Analyzing...' : 'Analyze Image'),
                  style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(56)),
                ),
                if (_age != null && _gender != null) ...[
                  const SizedBox(height: 24),
                  Row(children: [
                    _card(Icons.cake_outlined, 'Estimated Age', '${_age!.toStringAsFixed(1)} yrs', primary),
                    const SizedBox(width: 12),
                    _card(Icons.person_outline, 'Gender', _gender!, const Color(0xFF159B83)),
                  ]),
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    onPressed: _reset,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Analyze Another Photo'),
                  ),
                  const SizedBox(height: 12),
                  Center(
                    child: Text('Results are AI estimates and may not be accurate.',
                        style: TextStyle(color: Colors.grey.shade600, fontSize: 12)),
                  ),
                ],
              ]),
            ),
          ),
        ),
      );
}
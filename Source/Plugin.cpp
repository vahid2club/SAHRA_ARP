#include <juce_audio_utils/juce_audio_utils.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>
using namespace juce;

static const StringArray speeds { "1/4","1/8","1/8T","1/16","1/16T","1/32" };
static const double speedLen[] = { 1.0, 0.5, 1.0/3.0, 0.25, 1.0/6.0, 0.125 };
static const StringArray meters { "4/4","3/4","6/8","7/8","5/8" };
static const int meterNum[] = { 4,3,6,7,5 }, meterDen[] = { 4,4,8,8,8 };
static const StringArray modes { "Seq","Poly","Up","Down","Up/Down","Random" };
constexpr int ROWS = 8, STEPS = 32;

class Arp : public AudioProcessor
{
public:
    AudioProcessorValueTreeState params;
    std::atomic<int> mask[STEPS], vel[STEPS];   // rows bitmask and velocity per step
    std::atomic<int> playStep { -1 };

    Arp() : AudioProcessor(BusesProperties().withOutput("Out", AudioChannelSet::stereo(), true)),
            params(*this, nullptr, "P", layout())
    {
        for (int i = 0; i < STEPS; ++i) { mask[i] = 1 << (i % 3); vel[i] = 100; }
        chord.reserve(256); pending.reserve(256); voices.reserve(512);
    }

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        auto choice = [&](const char* id, const StringArray& s, int d)
            { l.add(std::make_unique<AudioParameterChoice>(ParameterID{id,1}, id, s, d)); };
        auto num = [&](const char* id, int lo, int hi, int d)
            { l.add(std::make_unique<AudioParameterInt>(ParameterID{id,1}, id, lo, hi, d)); };
        choice("speed", speeds, 1); choice("meter", meters, 0); choice("mode", modes, 0);
        num("length", 1, STEPS, 8); num("octaves", 1, 4, 1); num("gate", 5, 100, 80);
        num("strum", 0, 100, 0); num("shuffle", 0, 100, 0);
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"hold",1}, "hold", false));
        return l;
    }
    int get(const char* id) const { return (int) params.getRawParameterValue(id)->load(); }

    void prepareToPlay(double sr, int) override { sampleRate = sr; reset(); }
    void releaseResources() override { reset(); }
    void reset() override
    {
        chord.clear(); pending.clear(); voices.clear();
        std::fill(std::begin(down), std::end(down), false);
        freeP = origin = lastP = 0; lastStep = -1; counter = 0; playStep = -1;
    }

    void processBlock(AudioBuffer<float>& audio, MidiBuffer& midi) override
    {
        audio.clear();
        MidiBuffer out;
        double bpm = 120.0, hostP = 0.0; bool playing = false;
        if (auto* ph = getPlayHead())
            if (auto pos = ph->getPosition())
            {
                bpm = pos->getBpm().orFallback(120.0);
                hostP = pos->getPpqPosition().orFallback(0.0);
                playing = pos->getIsPlaying();
            }

        const int meter = get("meter");
        const double len = speedLen[get("speed")];
        const double beat = 4.0 / meterDen[meter];
        const double bar = beat * meterNum[meter];
        const double shuffle = get("shuffle") / 100.0 * len * 0.5;
        const bool hold = get("hold") != 0;
        const double inc = bpm / (60.0 * sampleRate);

        if (playing != wasPlaying)
        {
            flush(out, 0); wasPlaying = playing; lastStep = -1; freeP = 0;
            origin = playing ? std::floor(hostP / bar) * bar : 0.0;
            lastP = playing ? hostP : 0.0;
            if (!pending.empty()) { chord = pending; pending.clear(); }
            if (!playing)   // transport stopped: drop notes that are only latched
                chord.erase(std::remove_if(chord.begin(), chord.end(), [this](const Note& n) { return !down[n.number]; }), chord.end());
        }
        if (wasHold && !hold)   // hold switched off: keep only physically held keys
        {
            auto released = [this](const Note& n) { return !down[n.number]; };
            chord.erase(std::remove_if(chord.begin(), chord.end(), released), chord.end());
            pending.erase(std::remove_if(pending.begin(), pending.end(), released), pending.end());
        }
        wasHold = hold;

        auto it = midi.begin();
        for (int i = 0; i < audio.getNumSamples(); ++i)
        {
            const double p = playing ? hostP + i * inc : freeP;
            if (!playing) freeP += inc;
            if (p < lastP - 0.001) { flush(out, i); origin = std::floor(p / bar) * bar; lastStep = -1; }  // loop/jump
            lastP = p;

            for (; it != midi.end() && (*it).samplePosition <= i; ++it)
            {
                const auto m = (*it).getMessage();
                if (m.isNoteOn())
                {
                    const bool fresh = std::none_of(std::begin(down), std::end(down), [](bool b) { return b; });
                    const Note n { m.getNoteNumber(), m.getChannel(), m.getVelocity() };
                    down[n.number] = true;
                    if (fresh)   // new chord: start on the next beat
                    {
                        pending.clear();
                        startAt = p;
                        if (playing)
                        {
                            const double prev = std::floor(p / beat) * beat;
                            startAt = (p - prev < beat * 0.15) ? prev : prev + beat;
                        }
                        else if (!chord.empty()) startAt = origin + std::ceil((p - origin) / beat) * beat;
                        add(pending, n);
                    }
                    else add(pending.empty() ? chord : pending, n);
                }
                else if (m.isNoteOff())
                {
                    down[m.getNoteNumber()] = false;
                    if (!hold)
                    {
                        remove(chord, m.getNoteNumber()); remove(pending, m.getNoteNumber());
                        if (chord.empty()) flush(out, i);
                    }
                }
                else
                {
                    if (m.isAllNotesOff() || m.isAllSoundOff())
                    { flush(out, i); chord.clear(); pending.clear(); std::fill(std::begin(down), std::end(down), false); }
                    out.addEvent(m, i);
                }
            }

            if (!pending.empty() && p >= startAt)
            {
                flush(out, i); chord = pending; pending.clear();
                origin = startAt; lastStep = -1; counter = 0;
            }

            sendDue(out, i, p);

            if (chord.empty()) { playStep = -1; continue; }
            const double rel = p - origin;
            auto step = (long long) std::floor(rel / len);
            auto startOf = [&](long long k) { return k * len + ((k & 1) ? shuffle : 0.0); };
            if (rel < startOf(step)) --step;
            if (step >= 0 && step != lastStep)
            {
                lastStep = step;
                trigger((int) (step % get("length")), origin + startOf(step), startOf(step + 1) - startOf(step), len);
                sendDue(out, i, p);
            }
        }
        midi.swapWith(out);
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "PersaArp"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return true; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}

    void getStateInformation(MemoryBlock& d) override
    {
        auto state = params.copyState();
        for (int i = 0; i < STEPS; ++i)
        {
            state.setProperty("m" + String(i), mask[i].load(), nullptr);
            state.setProperty("v" + String(i), vel[i].load(), nullptr);
        }
        if (auto x = state.createXml()) copyXmlToBinary(*x, d);
    }
    void setStateInformation(const void* data, int size) override
    {
        if (auto x = getXmlFromBinary(data, size))
        {
            auto state = ValueTree::fromXml(*x);
            for (int i = 0; i < STEPS; ++i)
            {
                mask[i] = (int) state.getProperty("m" + String(i), 0);
                vel[i] = (int) state.getProperty("v" + String(i), 100);
            }
            params.replaceState(state);
        }
    }

private:
    struct Note { int number, channel, velocity; };
    struct Voice { int note, channel, velocity; double onAt, offAt; bool on; };
    std::vector<Note> chord, pending;
    std::vector<Voice> voices;
    bool down[128] {};
    Random random;
    double sampleRate = 44100, freeP = 0, origin = 0, lastP = 0, startAt = 0;
    long long lastStep = -1;
    int counter = 0;
    bool wasPlaying = false, wasHold = false;

    static void remove(std::vector<Note>& v, int n)
    { v.erase(std::remove_if(v.begin(), v.end(), [n](const Note& x) { return x.number == n; }), v.end()); }
    static void add(std::vector<Note>& v, const Note& n)
    {
        remove(v, n.number); v.push_back(n);
        std::sort(v.begin(), v.end(), [](const Note& a, const Note& b) { return a.number < b.number; });
    }
    void flush(MidiBuffer& out, int i)
    {
        for (auto& v : voices) if (v.on) out.addEvent(MidiMessage::noteOff(v.channel, v.note), i);
        voices.clear();
    }
    void sendDue(MidiBuffer& out, int i, double p)
    {
        for (size_t k = 0; k < voices.size();)
        {
            auto& v = voices[k];
            if (v.on && p >= v.offAt)
            { out.addEvent(MidiMessage::noteOff(v.channel, v.note), i); voices.erase(voices.begin() + (long) k); continue; }
            if (!v.on && p >= v.onAt)
            { out.addEvent(MidiMessage::noteOn(v.channel, v.note, (uint8) v.velocity), i); v.on = true; }
            ++k;
        }
    }
    void trigger(int s, double time, double stepLen, double len)
    {
        playStep = s;
        const int rows = mask[s].load(), mode = get("mode");
        if (rows == 0) return;
        const int n = (int) chord.size(), total = n * get("octaves");
        const double off = time + stepLen * get("gate") / 100.0;
        const double strum = get("strum") / 100.0 * len * 0.15;
        int played = 0;
        auto push = [&](int index)
        {
            const Note& h = chord[(size_t) (index % n)];
            const int note = h.number + 12 * (index / n);
            if (note > 127) return;
            const double on = time + strum * played++;
            voices.push_back({ note, h.channel, jlimit(1, 127, vel[s].load() * h.velocity / 100),
                               on, jmax(off, on + 0.02), false });
        };
        if (mode == 0) { for (int r = 0; r < ROWS; ++r) if (rows & (1 << r)) push(r); }
        else if (mode == 1) { for (int k = 0; k < total; ++k) push(k); }
        else
        {
            int idx = counter % total;
            if (mode == 3) idx = total - 1 - idx;
            if (mode == 4 && total > 1) { idx = counter % (2 * total - 2); if (idx >= total) idx = 2 * total - 2 - idx; }
            if (mode == 5) idx = random.nextInt(total);
            ++counter;
            push(idx);
        }
    }
};

const Colour bg(0xff24272b), panel(0xff33373d), line(0xff1a1c1f), accent(0xff3fc1d9), noteCol(0xff6fd3c0), text(0xffd8dde3);

struct Roll : Component, Timer
{
    Arp& a; bool paintOn = true;
    static constexpr int LEFT = 44, TOP = 22, VEL = 80;
    Roll(Arp& p) : a(p) { startTimerHz(30); }
    void timerCallback() override { repaint(); }
    float cw() const { return (getWidth() - LEFT) / (float) a.get("length"); }
    float ch() const { return (getHeight() - TOP - VEL) / (float) ROWS; }

    void paint(Graphics& g) override
    {
        g.fillAll(bg);
        const int length = a.get("length"), m = a.get("meter"), now = a.playStep.load();
        const double len = speedLen[a.get("speed")], beat = 4.0 / meterDen[m], bar = beat * meterNum[m];
        auto onLine = [](double t, double unit) { return std::abs(t / unit - std::round(t / unit)) < 0.001; };
        for (int r = 0; r < ROWS; ++r)
        {
            const float y = TOP + (ROWS - 1 - r) * ch();
            g.setColour(r % 2 ? panel.darker(0.2f) : panel);
            g.fillRect((float) LEFT, y, (float) (getWidth() - LEFT), ch() - 1);
            g.setColour(text);
            g.drawText(String(r + 1), 0, (int) y, LEFT - 8, (int) ch(), Justification::centredRight);
        }
        for (int s = 0; s < length; ++s)
        {
            const float x = LEFT + s * cw();
            const bool isBar = onLine(s * len, bar), isBeat = onLine(s * len, beat);
            if (s == now) { g.setColour(accent.withAlpha(0.18f)); g.fillRect(x, (float) TOP, cw(), (float) (getHeight() - TOP)); }
            g.setColour(isBar ? accent : isBeat ? Colour(0xff6a7078) : line);
            g.fillRect(x, (float) TOP, isBar ? 2.0f : 1.0f, (float) (getHeight() - TOP));
            if (isBeat) { g.setColour(text); g.drawText(String((int) std::round(std::fmod(s * len, bar) / beat) + 1), (int) x + 4, 0, 30, TOP, Justification::centredLeft); }
            for (int r = 0; r < ROWS; ++r)
                if (a.mask[s].load() & (1 << r))
                {
                    g.setColour(noteCol.withAlpha(0.45f + 0.55f * a.vel[s].load() / 127.0f));
                    g.fillRoundedRectangle(x + 2, TOP + (ROWS - 1 - r) * ch() + 2, cw() - 4, ch() - 5, 3.0f);
                }
            const float h = (VEL - 8) * a.vel[s].load() / 127.0f;
            g.setColour(accent);
            g.fillRect(x + 3, getHeight() - h, jmin(6.0f, cw() - 4), h);
        }
    }
    int stepAt(const MouseEvent& e) const { return jlimit(0, a.get("length") - 1, (int) ((e.x - LEFT) / cw())); }
    int rowAt(const MouseEvent& e) const { return ROWS - 1 - (int) ((e.y - TOP) / ch()); }
    bool inVel(const MouseEvent& e) const { return e.getMouseDownY() >= getHeight() - VEL; }
    void edit(const MouseEvent& e)
    {
        if (e.x < LEFT) return;
        const int s = stepAt(e);
        if (inVel(e)) a.vel[s] = jlimit(1, 127, (getHeight() - e.y) * 127 / (VEL - 8));
        else if (e.y >= TOP && e.y < getHeight() - VEL)
        {
            const int bit = 1 << jlimit(0, ROWS - 1, rowAt(e));
            a.mask[s] = paintOn ? (a.mask[s].load() | bit) : (a.mask[s].load() & ~bit);
        }
        repaint();
    }
    void mouseDown(const MouseEvent& e) override
    {
        if (e.x >= LEFT && e.y >= TOP && !inVel(e))
            paintOn = !(a.mask[stepAt(e)].load() & (1 << jlimit(0, ROWS - 1, rowAt(e))));
        edit(e);
    }
    void mouseDrag(const MouseEvent& e) override { edit(e); }
};

struct Editor : AudioProcessorEditor
{
    using State = AudioProcessorValueTreeState;
    Arp& a; Roll roll; LookAndFeel_V4 look;
    ComboBox combo[3]; std::unique_ptr<State::ComboBoxAttachment> comboAt[3];
    Slider knob[5]; std::unique_ptr<State::SliderAttachment> knobAt[5];
    Label labels[8];
    TextButton hold { "HOLD" }, clear { "Clear" }, imp { "Import" }, exp { "Export" }, oneBar { "1 Bar" };
    std::unique_ptr<State::ButtonAttachment> holdAt;
    std::unique_ptr<FileChooser> chooser;

    Editor(Arp& p) : AudioProcessorEditor(p), a(p), roll(p)
    {
        look.setColour(ComboBox::backgroundColourId, bg);
        look.setColour(PopupMenu::backgroundColourId, panel);
        look.setColour(Slider::rotarySliderFillColourId, accent);
        look.setColour(Slider::thumbColourId, text);
        look.setColour(TextButton::buttonColourId, bg);
        look.setColour(TextButton::buttonOnColourId, accent.darker(0.3f));
        setLookAndFeel(&look);

        const char* cid[] = { "speed", "meter", "mode" };
        const StringArray* lists[] = { &speeds, &meters, &modes };
        for (int i = 0; i < 3; ++i)
        {
            combo[i].addItemList(*lists[i], 1);
            addAndMakeVisible(combo[i]);
            comboAt[i] = std::make_unique<State::ComboBoxAttachment>(a.params, cid[i], combo[i]);
        }
        const char* kid[] = { "length", "octaves", "gate", "strum", "shuffle" };
        for (int i = 0; i < 5; ++i)
        {
            knob[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle(Slider::TextBoxRight, false, 34, 18);
            addAndMakeVisible(knob[i]);
            knobAt[i] = std::make_unique<State::SliderAttachment>(a.params, kid[i], knob[i]);
        }
        const char* names[] = { "Speed", "Meter", "Mode", "Length", "Octaves", "Gate", "Strum", "Shuffle" };
        for (int i = 0; i < 8; ++i)
        {
            labels[i].setText(names[i], dontSendNotification);
            labels[i].setJustificationType(Justification::centred);
            addAndMakeVisible(labels[i]);
        }
        hold.setClickingTogglesState(true);
        holdAt = std::make_unique<State::ButtonAttachment>(a.params, "hold", hold);
        clear.onClick = [this] { for (auto& m : a.mask) m = 0; };
        oneBar.onClick = [this]   // pattern length = one bar of the chosen meter
        {
            const int m = a.get("meter");
            knob[0].setValue(jlimit(1, STEPS, roundToInt(meterNum[m] * 4.0 / meterDen[m] / speedLen[a.get("speed")])), sendNotificationSync);
        };
        exp.onClick = [this] { file(true); };
        imp.onClick = [this] { file(false); };
        for (auto* c : std::initializer_list<Component*> { &hold, &clear, &oneBar, &imp, &exp, &roll }) addAndMakeVisible(c);
        setResizable(true, true);
        setResizeLimits(820, 420, 1600, 900);
        setSize(960, 520);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    void file(bool save)
    {
        chooser = std::make_unique<FileChooser>(save ? "Export preset" : "Import preset", File(), "*.parp");
        const int flags = save ? FileBrowserComponent::saveMode | FileBrowserComponent::warnAboutOverwriting
                               : FileBrowserComponent::openMode;
        chooser->launchAsync(flags | FileBrowserComponent::canSelectFiles, [this, save](const FileChooser& fc)
        {
            auto f = fc.getResult();
            if (f == File()) return;
            MemoryBlock data;
            if (save) { a.getStateInformation(data); f.withFileExtension("parp").replaceWithData(data.getData(), data.getSize()); }
            else if (f.loadFileAsData(data)) a.setStateInformation(data.getData(), (int) data.getSize());
        });
    }
    void paint(Graphics& g) override
    {
        g.fillAll(panel);
        g.setColour(accent); g.setFont(20.0f);
        g.drawText("PersaArp", 12, 6, 150, 26, Justification::centredLeft);
    }
    void resized() override
    {
        auto r = getLocalBounds().reduced(8);
        auto top = r.removeFromTop(30);
        for (auto* b : { &hold, &exp, &imp, &clear, &oneBar }) b->setBounds(top.removeFromRight(80).reduced(3));
        auto bar = r.removeFromTop(64);
        const int w = bar.getWidth() / 8;
        for (int i = 0; i < 8; ++i)
        {
            auto cell = bar.removeFromLeft(w).reduced(3);
            labels[i].setBounds(cell.removeFromBottom(18));
            if (i < 3) combo[i].setBounds(cell.reduced(0, 6));
            else knob[i - 3].setBounds(cell);
        }
        roll.setBounds(r.withTrimmedTop(6));
    }
};

AudioProcessorEditor* Arp::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Arp(); }

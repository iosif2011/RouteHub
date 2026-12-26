#include <juce_audio_utils/juce_audio_utils.h>

// Ring buffer between two audio clocks; resamples and corrects drift.
struct Pipe
{
    static constexpr int size = 65536;
    juce::AbstractFifo fifo { size };
    juce::AudioBuffer<float> data { 2, size }, in { 2, size }, out { 2, 16384 };
    juce::LagrangeInterpolator interp[2];
    std::atomic<double> srcRate { 48000.0 };
    std::atomic<int> block { 512 };
    bool primed = false;

    void reset() { fifo.reset(); primed = false; for (auto& i : interp) i.reset(); }

    void push (const float* l, const float* r, int n)
    {
        block = n;
        auto w = fifo.write (n);
        const float* src[] = { l, r };
        for (int c = 0; c < 2; ++c)
        {
            if (w.blockSize1 > 0) data.copyFrom (c, w.startIndex1, src[c], w.blockSize1);
            if (w.blockSize2 > 0) data.copyFrom (c, w.startIndex2, src[c] + w.blockSize1, w.blockSize2);
        }
    }

    void addTo (float* const* dst, int channels, int n, double dstRate)
    {
        n = juce::jmin (n, out.getNumSamples());
        const double rate = srcRate;
        const int target = juce::jmax (block * 2, (int) (rate * 0.02));
        int ready = fifo.getNumReady();
        if (! primed && ready < target) return;
        primed = true;
        if (ready > target * 4) { fifo.finishedRead (ready - target); ready = target; }
        const double ratio = rate / dstRate * (1.0 + juce::jlimit (-0.005, 0.005, 0.005 * (ready - target) / target));
        const int need = (int) std::ceil (n * ratio) + 4;
        if (ready < need) { primed = false; return; }

        int s1, n1, s2, n2, used = 0;
        fifo.prepareToRead (need, s1, n1, s2, n2);
        for (int c = 0; c < 2; ++c)
        {
            in.copyFrom (c, 0, data, c, s1, n1);
            if (n2 > 0) in.copyFrom (c, n1, data, c, s2, n2);
            used = interp[c].process (ratio, in.getReadPointer (c), out.getWritePointer (c), n);
        }
        fifo.finishedRead (used);
        for (int c = 0; c < juce::jmin (2, channels); ++c)
            juce::FloatVectorOperations::add (dst[c], out.getReadPointer (c), n);
    }
};

struct Port : juce::AudioIODeviceCallback
{
    std::unique_ptr<juce::AudioIODevice> device;
    Pipe* writeTo = nullptr;             // set for the mic
    Pipe* readFrom[2] = { nullptr, nullptr }; // set for headphones
    double rate = 48000.0;

    bool open (juce::AudioIODeviceType& type, const juce::String& name, bool isMic)
    {
        device.reset (type.createDevice (isMic ? juce::String() : name, isMic ? name : juce::String()));
        if (device == nullptr) return false;
        juce::BigInteger ins, outs;
        (isMic ? ins : outs).setRange (0, 2, true);
        auto rates = device->getAvailableSampleRates();
        if (rates.isEmpty()) return false;
        if (device->open (ins, outs, rates[0], device->getDefaultBufferSize()).isNotEmpty()) return false;
        rate = device->getCurrentSampleRate();
        if (isMic) writeTo->srcRate = rate;
        device->start (this);
        return true;
    }

    void close() { if (device != nullptr) { device->stop(); device->close(); device.reset(); } }

    void audioDeviceIOCallbackWithContext (const float* const* input, int numIn, float* const* output, int numOut,
                                           int n, const juce::AudioIODeviceCallbackContext&) override
    {
        for (int c = 0; c < numOut; ++c) juce::FloatVectorOperations::clear (output[c], n);
        if (writeTo != nullptr && numIn > 0) writeTo->push (input[0], input[0], n);
        for (auto* p : readFrom) if (p != nullptr) p->addTo (output, numOut, n, rate);
    }
    void audioDeviceAboutToStart (juce::AudioIODevice*) override {}
    void audioDeviceStopped() override {}
};

struct Processor : juce::AudioProcessor, juce::AsyncUpdater
{
    std::unique_ptr<juce::AudioIODeviceType> type { juce::AudioIODeviceType::createAudioIODeviceType_WASAPI (juce::WASAPIDeviceMode::shared) };
    Pipe micPipe, mix1, mix2;
    Port mic, hp1, hp2;
    juce::String names[3], status { "Stopped" };
    std::atomic<bool> running { false };
    juce::SpinLock lock;

    Processor() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                                   .withOutput ("Out", juce::AudioChannelSet::stereo()))
    {
        if (type != nullptr) type->scanForDevices();
        mic.writeTo = &micPipe;
        hp1.readFrom[0] = &mix1; hp1.readFrom[1] = &micPipe;
        hp2.readFrom[0] = &mix2;
    }
    ~Processor() override { cancelPendingUpdate(); stop(); }

    void stop()
    {
        running = false;
        mic.close(); hp1.close(); hp2.close();
        status = "Stopped";
    }

    void start()
    {
        stop();
        if (type == nullptr || names[0].isEmpty() || names[1].isEmpty() || names[2].isEmpty())
        { status = "Pick all three devices"; return; }
        { const juce::SpinLock::ScopedLockType l (lock); micPipe.reset(); mix1.reset(); mix2.reset(); }
        if (mic.open (*type, names[0], true) && hp1.open (*type, names[1], false) && hp2.open (*type, names[2], false))
        { running = true; status = "Running"; }
        else
        { stop(); status = "Could not open a device"; }
    }

    void prepareToPlay (double sr, int) override { mix1.srcRate = sr; mix2.srcRate = sr; }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer&) override
    {
        if (isNonRealtime() || ! running || b.getNumChannels() == 0) return; // exports stay normal
        const juce::SpinLock::ScopedTryLockType l (lock);
        if (! l.isLocked()) return;
        auto* left = b.getReadPointer (0);
        auto* right = b.getReadPointer (b.getNumChannels() > 1 ? 1 : 0);
        mix1.push (left, right, b.getNumSamples());
        mix2.push (left, right, b.getNumSamples());
        b.clear(); // the plugin plays the headphones itself
    }

    void handleAsyncUpdate() override { start(); }

    void getStateInformation (juce::MemoryBlock& m) override
    {
        juce::MemoryOutputStream s (m, false);
        for (auto& n : names) s.writeString (n);
    }
    void setStateInformation (const void* d, int size) override
    {
        juce::MemoryInputStream s (d, (size_t) size, false);
        for (auto& n : names) n = s.readString();
        triggerAsyncUpdate();
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "RouteHub"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
};

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    Processor& p;
    juce::ComboBox box[3];
    juce::Label label[3], status;
    juce::TextButton go { "Start" }, off { "Stop" };

    Editor (Processor& proc) : AudioProcessorEditor (proc), p (proc)
    {
        const char* titles[] = { "Mic", "Headphone 1 (FL + mic)", "Headphone 2 (FL only)" };
        for (int i = 0; i < 3; ++i)
        {
            label[i].setText (titles[i], juce::dontSendNotification);
            if (p.type != nullptr) box[i].addItemList (p.type->getDeviceNames (i == 0), 1);
            box[i].setText (p.names[i], juce::dontSendNotification);
            box[i].onChange = [this, i] { p.names[i] = box[i].getText(); };
            label[i].setColour (juce::Label::textColourId, juce::Colours::black);
            addAndMakeVisible (label[i]); addAndMakeVisible (box[i]);
        }
        status.setColour (juce::Label::textColourId, juce::Colours::black);
        go.onClick = [this] { p.start(); };
        off.onClick = [this] { p.stop(); };
        addAndMakeVisible (go); addAndMakeVisible (off); addAndMakeVisible (status);
        setSize (420, 246);
        startTimerHz (5);
    }
    void timerCallback() override { status.setText (p.status, juce::dontSendNotification); }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colours::lime);
        g.setColour (juce::Colours::black);
        g.setFont (22.0f);
        g.drawText ("RouteHub", 12, 8, 200, 28, juce::Justification::centredLeft);
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (12);
        area.removeFromTop (36);
        for (int i = 0; i < 3; ++i)
        {
            auto row = area.removeFromTop (38).reduced (0, 4);
            label[i].setBounds (row.removeFromLeft (170));
            box[i].setBounds (row);
        }
        auto row = area.removeFromTop (44).reduced (0, 6);
        go.setBounds (row.removeFromLeft (90)); row.removeFromLeft (8);
        off.setBounds (row.removeFromLeft (90)); row.removeFromLeft (8);
        status.setBounds (row);
    }
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
